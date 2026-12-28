#version 330
in vec3 pos;
in vec3 norm;
in vec2 uv;
out vec4 frag;
uniform vec3 eye;
uniform vec3 base;
uniform vec3 bases[22];
uniform int kind;
uniform sampler2DShadow shadow;
uniform mat4 sun;

float hash(vec2 p){
    vec3 a=fract(vec3(p.xyx)*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
float noise(vec2 p){
    vec2 k=floor(p),u=fract(p);
    u=u*u*(3.-2.*u);
    return mix(mix(hash(k),hash(k+vec2(1,0)),u.x),mix(hash(k+vec2(0,1)),hash(k+1.),u.x),u.y);
}
float shade(vec3 p){
    vec3 q=(sun*vec4(p,1.)).xyz*.5+.5;
    if(any(greaterThan(abs(q-.5),vec3(.497))))return 1.;
    float s=0.;
    for(int i=0;i<16;++i){
        float a=float(i)*2.39996;
        s+=texture(shadow,q+vec3(vec2(cos(a),sin(a))*sqrt(float(i))*.00048,-.00015));
    }
    return s/16.;
}
void main(){
    vec3 v=normalize(eye-pos), n=normalize(norm);
    if(dot(n,v)<0.)n=-n;
    vec3 l=normalize(vec3(-.72,-.44,1.3));
    vec3 r=reflect(-v,n);
    float edge=pow(1.-max(0.,dot(n,v)),3.);
    float gloss=pow(max(0.,dot(normalize(l+v),n)),72.);
    float lit=shade(pos+.0009*n);
    vec3 c=base;
    float alpha=1.;
    float fleck=hash(gl_FragCoord.xy)-.5;
    float sky=.5+.5*n.z;
    vec3 env=mix(vec3(.32,.273,.23),vec3(.52,.57,.65),sky);
    if(kind==1){
        vec2 p=pos.xy+pos.z*vec2(.16,.3);
        float f=noise(p*vec2(4,32));
        p.y+=.004*f+.001*noise(p*vec2(13,60));
        c*=.77+.22*noise(p*vec2(6,270))+.14*noise(p*vec2(12,760))+.2*f+.1*fleck;
        c*=.92+.11*hash(vec2(floor(pos.y*8.33),1));
        c*=.7+.3*smoothstep(.00,.009,abs(fract(pos.y*8.33)-.5));
    }
    if(kind==2){
        float d=min(min(uv.x,1.-uv.x)*.45,min(uv.y,1.-uv.y)*.72);
        float stripe=min(abs(d-.020)-.004,min(abs(d-.033)-.0015,abs(d-.009)-.001));
        c=mix(vec3(.57,.102,.056),c,smoothstep(-.00035,.00035,stripe));
        c*=.98+.09*fleck+.02*sin(uv.y*950.)+.024*sin(uv.x*830.);
    }
    if(kind==3){
        float u=pos.x+.49*pos.z+.3*pos.y;
        float stripes=smoothstep(.015,.13,abs(fract(u*.94)-.5))*smoothstep(.01,.17,abs(fract((pos.z+.24*pos.x)*1.24)-.5));
        float patch=1.-smoothstep(.48,1.,abs(u-.48));
        c*=.8+.035*noise(pos.xz*12.)+.09*fleck;
        c+=vec3(.29,.215,.13)*patch*stripes;
        c*=.76+.18*pos.z;
    }
    vec3 col=c*(env+vec3(.76,.67,.54)*max(0.,dot(n,l))*lit);
    col+=.075*gloss*lit+.026*edge;
    float band=1.-smoothstep(.035,.075,abs(r.x+.7));
    float strip=1.-smoothstep(.015,.04,abs(r.x-.6));
    float window=(band+.72*strip)*smoothstep(-.48,.08,r.z);
    if(kind==4){
        alpha=clamp(.115+.71*edge+.50*window+.5*gloss,.11,.95);
        col=mix(vec3(.12,.22,.24),vec3(.96,.96,.91),.55*edge+.31*sky)+window*.84+gloss;
        if(r.z<-.4)col*=.3;
    }
    if(kind==5){
        col=c*(.32+.41*sky+.20*lit)+vec3(.64,.45,.12)*edge+.42*window+.9*gloss;
        col=mix(col,vec3(.895,.697,.396),.14);
        alpha=1.;
        col+=vec3(.33,.31,.16)*smoothstep(.7,1.,n.z);
    }
    if(kind==6)col=c*(.55+.6*sky+.5*window+.19*lit)+gloss*.43+window*.09;
    if(kind==7)col*=1.+.13*fleck;
    if((kind==2 || kind==1) && abs(pos.z)<.03){
        float occlusion=0.;
        for(int i=0;i<22;i++){
            vec3 delta=pos-bases[i];
            float radius=i==14?.083:.042;
            if(i==15 || i==16){
                delta.y=max(0.,abs(delta.y)-.07);
                radius=.016;
            }
            float d=length(delta)/radius;
            occlusion+=.68*exp(-1.6*d*d)+.10*exp(-.26*d*d);
        }
        col*=1.-min(.74,occlusion);
    }
    frag=vec4(pow(clamp(col,0.,1.),vec3(.4545)),alpha);
}
