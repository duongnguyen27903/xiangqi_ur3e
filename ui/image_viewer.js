() => {
  const id = __IMAGE_ID__;
  // Browser-only: no robot/gripper action, no additional camera stream.
  const root = document.getElementById(id);
  if (!root) return;
  const readFrame = () => {
    const video = [...root.querySelectorAll('video')].find(v => v.videoWidth && v.videoHeight);
    if (video) {
      const c = document.createElement('canvas');
      c.width = video.videoWidth; c.height = video.videoHeight;
      c.getContext('2d').drawImage(video, 0, 0);
      return c.toDataURL('image/jpeg', 0.92);
    }
    const image = [...root.querySelectorAll('img')].find(i => i.complete && i.naturalWidth > 32 && i.naturalHeight > 32);
    return image ? (image.currentSrc || image.src) : null;
  };
  const existing = document.getElementById('xiangqi-image-dialog');
  if (existing) { existing.close(); existing.remove(); }
  const previousFocus = document.activeElement;
  const d = document.createElement('dialog'); d.id = 'xiangqi-image-dialog';
  d.setAttribute('aria-label', 'Xem ảnh phóng to');
  Object.assign(d.style, {width:'min(96vw, 1600px)',height:'92vh',maxWidth:'96vw',maxHeight:'92vh',padding:'0',border:'1px solid #5b6572',borderRadius:'10px',background:'#151a21',color:'#fff',overflow:'hidden',boxSizing:'border-box'});
  const panel = document.createElement('div'); Object.assign(panel.style,{display:'flex',flexDirection:'column',height:'100%',minHeight:'0'});
  const bar = document.createElement('div'); Object.assign(bar.style,{display:'flex',gap:'10px',alignItems:'center',padding:'10px 14px',flexWrap:'wrap',background:'#222b36'});
  const title = document.createElement('strong'); title.textContent='Xem ảnh phóng to · ảnh chụp tại thời điểm mở/làm mới'; title.style.flex='1';
  const makeButton = (text,fn) => { const b=document.createElement('button');b.type='button';b.textContent=text;Object.assign(b.style,{padding:'7px 12px',border:'1px solid #7b899a',borderRadius:'6px',color:'#fff',background:'#394657',cursor:'pointer'});b.addEventListener('click',fn);return b; };
  const stage=document.createElement('div');Object.assign(stage.style,{flex:'1',minHeight:'0',display:'flex',alignItems:'center',justifyContent:'center',overflow:'auto',padding:'8px'});
  const image=document.createElement('img');image.alt='Ảnh camera phóng to';Object.assign(image.style,{maxWidth:'100%',maxHeight:'100%',objectFit:'contain',display:'block'});
  const note=document.createElement('p');note.textContent='Chưa có ảnh. Bật camera hoặc tạo ảnh trước, sau đó nhấn Làm mới.';note.style.padding='12px';
  const refresh=()=>{let src=null;try{src=readFrame();}catch(e){console.warn('Image viewer:',e);} if(src){image.src=src;image.style.display='block';note.hidden=true;}else{image.removeAttribute('src');image.style.display='none';note.hidden=false;}};
  image.addEventListener('error',()=>{image.style.display='none';note.hidden=false;note.textContent='Ảnh không còn khả dụng. Nhấn Làm mới để lấy ảnh hiện tại.';});
  const close=makeButton('Đóng (Esc)',()=>d.close());
  bar.append(title,makeButton('Làm mới',refresh),close);stage.append(image,note);panel.append(bar,stage);d.append(panel);
  d.addEventListener('click',e=>{if(e.target===d)d.close();});
  d.addEventListener('close',()=>{d.remove();previousFocus?.focus?.();},{once:true});
  document.body.append(d);refresh();d.showModal();close.focus();
}
