/* Show signed deviations with a fixed gain floor. Compute stays in coupled-core. */
(function(root){
  "use strict";
  function quantize(values, mean, scale) {
    const bytes=new Uint8ClampedArray(values.length);
    for(let i=0;i<bytes.length;i++) bytes[i]=127.5+127.5*(values[i]-mean)/scale;
    return bytes;
  }
  function gpu(canvas) {
    const gl=canvas.getContext("webgl2",{alpha:false, antialias:false, preserveDrawingBuffer:true});
    if(!gl) return null;
    const program=gl.createProgram();
    function attach(type,code) {
      const shader=gl.createShader(type);
      gl.shaderSource(shader,code);
      gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program,shader);
      gl.deleteShader(shader);
    }
    attach(gl.VERTEX_SHADER,`#version 300 es
    out vec2 uv;
    void main() {
      vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      uv=vec2(p.x,1.-p.y);
      gl_Position=vec4(2.*p-1.,0.,1.);
    }`);
    attach(gl.FRAGMENT_SHADER,`#version 300 es
    precision highp float;
    uniform sampler2D samples;
    in vec2 uv;
    out vec4 color;
    void main() {
      float t=texture(samples,uv).r;
      vec3 ink=vec3(16.,21.,27.);
      vec3 mint=vec3(54.,159.,157.);
      vec3 gold=vec3(255.,230.,157.);
      color=vec4(mix(mix(ink,mint,min(1.,t*1.6)),gold,clamp((t-.625)/.375,0.,1.))/255.,1.);
    }`);
    gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const texture=gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,texture);
    for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])
      gl.texParameteri(gl.TEXTURE_2D,axis,gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    return {engine:"WebGL 2",paint(bytes,n) {
      gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,n,n,0,gl.RED,gl.UNSIGNED_BYTE,new Uint8Array(bytes.buffer));
      gl.drawArrays(gl.TRIANGLES,0,3);
    }};
  }
  function renderer(canvas) {
    let active;
    try { active=gpu(canvas); } catch { active=null; }
    if(active) return active;
    if(!canvas.getContext("2d")) {
      const next=canvas.cloneNode();
      canvas.replaceWith(next);
      canvas=next;
    }
    const ctx=canvas.getContext("2d");
    const buffer=document.createElement("canvas");
    return {engine:"Canvas 2D",paint(bytes,n) {
      buffer.width=buffer.height=n;
      const c=buffer.getContext("2d");
      const image=c.createImageData(n,n);
      for(let j=0;j<bytes.length;j++) {
        const a=Math.min(1,bytes[j]/255*1.6), b=Math.max(0,(bytes[j]/255-.625)/.375);
        const offset=j*4;
        image.data[offset]=16+38*a+201*b;
        image.data[offset+1]=21+138*a+71*b;
        image.data[offset+2]=27+130*a;
        image.data[offset+3]=255;
      }
      c.putImageData(image,0,0);
      ctx.drawImage(buffer,0,0,canvas.width,canvas.height);
    }};
  }
  if(typeof module!=="undefined") module.exports={quantize};
  else root.V1Display={renderer,quantize};
})(globalThis);
