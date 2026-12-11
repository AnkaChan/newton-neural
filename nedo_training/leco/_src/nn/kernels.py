"""CSR neighbor means with FP32 accumulation in forward and backward."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


# Packed batches change vertex count; reuse kernels across those sizes.
@triton.jit(do_not_specialize=["N"])
def _mean(X, SOURCES, ROWPTR, OUT, N, WIDTH: tl.constexpr,
          DEGREE: tl.constexpr, CHANNELS: tl.constexpr):
    node = tl.program_id(0) * 4 + tl.arange(0, 4)
    slot = tl.arange(0, DEGREE)
    channel = tl.arange(0, CHANNELS)
    begin = tl.load(ROWPTR + node, node < N, 0)
    end = tl.load(ROWPTR + node + 1, node < N, 0)
    edge = begin[:, None] + slot[None, :]
    valid = (node[:, None] < N) & (edge < end[:, None])
    source = tl.load(SOURCES + edge, valid, 0)
    value = tl.load(X + source[:, :, None] * WIDTH + channel[None, None, :],
                    valid[:, :, None] & (channel[None, None, :] < WIDTH), 0).to(tl.float32)
    total = tl.sum(value, 1)
    degree = tl.maximum(end - begin, 1)[:, None].to(tl.float32)
    reciprocal = libdevice.rcp_rn(degree)
    quotient = total * reciprocal
    # Correct reciprocal rounding before converting the mean to the input dtype.
    mean = tl.fma(tl.fma(-quotient, degree, total), reciprocal, quotient)
    tl.store(OUT + node[:, None] * WIDTH + channel[None, :], mean,
             (node[:, None] < N) & (channel[None, :] < WIDTH))


@triton.jit(do_not_specialize=["N"])
def _mean_backward(GRAD, SOURCES, ROWPTR, OUT, N, WIDTH: tl.constexpr,
                   DEGREE: tl.constexpr, CHANNELS: tl.constexpr):
    node = tl.program_id(0) * 4 + tl.arange(0, 4)
    slot = tl.arange(0, DEGREE)
    channel = tl.arange(0, CHANNELS)
    begin = tl.load(ROWPTR + node, node < N, 0)
    end = tl.load(ROWPTR + node + 1, node < N, 0)
    edge = begin[:, None] + slot[None, :]
    valid = (node[:, None] < N) & (edge < end[:, None])
    source = tl.load(SOURCES + edge, valid, 0)
    grad = tl.load(GRAD + node[:, None] * WIDTH + channel[None, :],
                   (node[:, None] < N) & (channel[None, :] < WIDTH), 0).to(tl.float32)
    grad = tl.div_rn(grad, tl.maximum(end - begin, 1)[:, None].to(tl.float32))
    tl.atomic_add(OUT + source[:, :, None] * WIDTH + channel[None, None, :],
                  tl.broadcast_to(grad[:, None, :], (4, DEGREE, CHANNELS)),
                  valid[:, :, None] & (channel[None, None, :] < WIDTH), sem='relaxed')


@torch.library.custom_op('leco::csr_mean', mutates_args=(), device_types='cuda')
def csr_mean(x: torch.Tensor, sources: torch.Tensor, row_ptr: torch.Tensor,
             max_degree: int) -> torch.Tensor:
    output = torch.empty_like(x)
    if x.shape[0]:
        _mean[(triton.cdiv(x.shape[0], 4),)](
            x, sources, row_ptr, output, x.shape[0], x.shape[1],
            triton.next_power_of_2(max(1, max_degree)), triton.next_power_of_2(x.shape[1]),
            num_warps=1)
    return output


@csr_mean.register_fake
def _fake_mean(x, sources, row_ptr, max_degree):
    return torch.empty_like(x)


@torch.library.custom_op('leco::csr_mean_backward', mutates_args=(), device_types='cuda')
def csr_mean_backward(grad: torch.Tensor, sources: torch.Tensor, row_ptr: torch.Tensor,
                      max_degree: int) -> torch.Tensor:
    output = torch.zeros(grad.shape, device=grad.device, dtype=torch.float32)
    if grad.shape[0]:
        _mean_backward[(triton.cdiv(grad.shape[0], 4),)](
            grad.contiguous(), sources, row_ptr, output, grad.shape[0], grad.shape[1],
            triton.next_power_of_2(max(1, max_degree)), triton.next_power_of_2(grad.shape[1]),
            num_warps=1)
    return output.to(grad.dtype)


@csr_mean_backward.register_fake
def _fake_mean_backward(grad, sources, row_ptr, max_degree):
    return torch.empty_like(grad)


def _setup_context(ctx, inputs, output):
    _, sources, row_ptr, max_degree = inputs
    ctx.save_for_backward(sources, row_ptr)
    ctx.max_degree = max_degree


def _backward(ctx, grad):
    return csr_mean_backward(grad, *ctx.saved_tensors, ctx.max_degree), None, None, None


csr_mean.register_autograd(_backward, setup_context=_setup_context)
