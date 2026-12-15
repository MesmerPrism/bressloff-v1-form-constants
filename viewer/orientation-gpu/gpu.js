// WebGL2 fragment passes over four RGBA texels per cortical site.
(function(root){
  'use strict';
  const M=root.orientationField;
  const {N,K,SIZE}=M, groups=K/4;
  const vertex=`#version 300 es
  void main(){
    gl_Position=vec4(gl_VertexID==1?3.0:-1.0,gl_VertexID==2?3.0:-1.0,0.0,1.0);
  }`;
  const header=`#version 300 es
  precision highp float;
  precision highp int;
  precision highp sampler2D;
  const int N=${N}, G=${groups}, K=${K};
  layout(location=0) out vec4 result;
  `;
  const response=`
    uniform sampler2D u;
    void main(){
      vec4 f=tanh(texelFetch(u,ivec2(gl_FragCoord.xy),0));
      result=f/(1.0-${M.BIAS}*f);
    }`;
  const row=`
    uniform sampler2D field, trig;
    void main(){
      ivec2 ij=ivec2(gl_FragCoord.xy);
      vec4 z=vec4(0.0);
      for(int r=0;r<N;r++){
        vec2 t=texelFetch(trig,ivec2(r,ij.x/G),0).rg;
        z+=(t.x+t.y)*texelFetch(field,ivec2(r*G+ij.x%G,ij.y),0);
      }
      result=z;
    }`;
  const col=`
    uniform sampler2D field, trig, factor;
    uniform int filterOn;
    void main(){
      ivec2 ij=ivec2(gl_FragCoord.xy);
      int inv=((N-ij.x/G)%N)*G+ij.x%G;
      vec4 z=vec4(0.0);
      for(int r=0;r<N;r++){
        vec2 t=texelFetch(trig,ivec2(r,ij.y),0).rg;
        z+=t.x*texelFetch(field,ivec2(ij.x,r),0)+t.y*texelFetch(field,ivec2(inv,r),0);
      }
      result=z/float(N);
      if(filterOn==1) result*=texelFetch(factor,ij,0);
    }`;
  const integrate=`
    uniform sampler2D f, u, influence, stimulus, startField;
    uniform float w[K], scale, gain, drive;
    void main(){
      ivec2 ij=ivec2(gl_FragCoord.xy);
      vec4 angular=vec4(0.0);
      int base=(ij.x%G)*4;
      for(int j=0;j<G;j++){
        vec4 v=texelFetch(f,ivec2((ij.x/G)*G+j,ij.y),0);
        for(int k=0;k<4;k++){
          int id=base+K-4*j-k;
          angular+=v[k]*vec4(w[id%K],w[(id+1)%K],w[(id+2)%K],w[(id+3)%K]);
        }
      }
      vec4 rhs=gain*(angular+texelFetch(influence,ij,0))-texelFetch(u,ij,0)+drive*texelFetch(stimulus,ij,0);
      result=texelFetch(startField,ij,0)+scale*rhs;
    }`;

  function create(){
    const canvas=document.createElement('canvas');
    const gl=canvas.getContext('webgl2',{antialias:false,depth:false,stencil:false});
    if(!gl||!gl.getExtension('EXT_color_buffer_float'))
      throw Error('This browser does not support WebGL2 float framebuffers.');
    function program(body){
      const p=gl.createProgram();
      for(const [type,src] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,header+body]]){
        const sh=gl.createShader(type);
        gl.shaderSource(sh,src);
        gl.compileShader(sh);
        if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
        gl.attachShader(p,sh);
        gl.deleteShader(sh);
      }
      gl.linkProgram(p);
      if(!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
      return p;
    }
    const shaders=[response,row,col,integrate].map(program);
    const fb=gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
    gl.viewport(0,0,N*groups,N);
    gl.disable(gl.DITHER);
    const textures={};
    for(const key of ['startField','mid','f','row','spec','lateral','out','stimulus','kernel0','kernel60','trig']){
      const tex=gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D,tex);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      const table=key==='trig';
      const source=table?M.trig:key==='stimulus'?M.input:key.startsWith('kernel')?M.symbol(+key.slice(6)):null;
      gl.texImage2D(gl.TEXTURE_2D,0,table?gl.RG32F:gl.RGBA32F,table?N:N*groups,N,0,
                    table?gl.RG:gl.RGBA,gl.FLOAT,source);
      textures[key]=tex;
    }
    const weights=M.local();
    function draw(shader,target,samplers,options){
      const p=shaders[shader];
      gl.useProgram(p);
      const bind=name=>gl.getUniformLocation(p,name);
      let i=0;
      for(const [name,key] of Object.entries(samplers)){
        gl.activeTexture(gl.TEXTURE0+i);
        gl.bindTexture(gl.TEXTURE_2D,textures[key]);
        gl.uniform1i(bind(name),i++);
      }
      if(shader===2) gl.uniform1i(bind('filterOn'),options);
      if(shader===3){
        gl.uniform1fv(bind('w[0]'),weights);
        for(const [key,value] of Object.entries(options)) gl.uniform1f(bind(key),value);
      }
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,textures[target],0);
      if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) throw Error('Incomplete float framebuffer.');
      gl.drawArrays(gl.TRIANGLES,0,3);
    }
    function step(state,{gain,dt,drive,aperture}){
      if(gl.isContextLost()) throw Error('WebGL context lost.');
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D,textures.startField);
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,N*groups,N,gl.RGBA,gl.FLOAT,state);
      for(const [u,end,scale] of [['startField','mid',dt/2],['mid','out',dt]]){
        draw(0,'f',{u});
        draw(1,'row',{field:'f',trig:'trig'});
        draw(2,'spec',{field:'row',trig:'trig',factor:'kernel'+aperture},1);
        draw(1,'row',{field:'spec',trig:'trig'});
        draw(2,'lateral',{field:'row',trig:'trig',factor:'kernel'+aperture},0);
        draw(3,end,{f:'f',u,influence:'lateral',stimulus:'stimulus',startField:'startField'},{gain,drive,scale});
      }
      const result=new Float32Array(SIZE);
      gl.readPixels(0,0,N*groups,N,gl.RGBA,gl.FLOAT,result);
      const error=gl.getError();
      if(error!==gl.NO_ERROR||gl.isContextLost()) throw Error('GPU readback failed ('+error+').');
      return result;
    }
    return {step};
  }
  root.orientationGpu={create};
})(globalThis);
