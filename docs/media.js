// Supply the original H.264 file first. Browsers without AVC decoding use VP9.
export function recordingSources(base, highProfileLevel = '1e') {
  return `<source src="${base}.mp4" type='video/mp4; codecs="avc1.6400${highProfileLevel}"'>
          <source src="${base}.webm" type='video/webm; codecs="vp9"'>`;
}
