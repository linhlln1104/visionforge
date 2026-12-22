// Gradio's webcam Stop pauses frame delivery but leaves the physical track open.
// This component owns its stream and closes every track on stop or tab change.
const find = selector => element.querySelector(selector)
const video = find("video")
const view = find("img")
const start = find(".start")
const end = find(".stop")
const slider = find("input")
const note = find("#paper-live-status")
const canvas = document.createElement("canvas")
const ctx = canvas.getContext("2d")
let session = null

slider.oninput = () => { find("output").textContent = Number(slider.value).toFixed(2) }

function stop(message = "Camera stopped.") {
  session?.abort()
  session = null
  for (const track of video.srcObject?.getTracks() || []) track.stop()
  video.srcObject = null
  view.removeAttribute("src")
  view.hidden = true
  note.textContent = message
  start.disabled = false
  end.disabled = true
}

end.onclick = () => stop()
const observer = new ResizeObserver(() => {
  if (session && !start.getClientRects().length) stop()
  if (!start.isConnected) observer.disconnect()
})
observer.observe(start)

start.onclick = async () => {
  start.disabled = true
  end.disabled = false
  note.textContent = "Waiting for camera access…"
  session = new AbortController()
  const signal = session.signal
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop() }, {signal})
  window.addEventListener("pagehide", () => stop(), {signal})
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {width: {ideal: 1280}, height: {ideal: 720}}, audio: false
    })
    if (signal.aborted) {
      stream.getTracks().forEach(t => t.stop())
      return
    }
    video.srcObject = stream
    stream.getVideoTracks()[0].onended = () => {
      if (!signal.aborted) stop("Camera disconnected.")
    }
    await video.play()
    let rotation = null
    let count = 0
    while (!signal.aborted) {
      const w = video.videoWidth, h = video.videoHeight
      const fit = Math.min(1, 1280 / Math.max(w, h))
      if (canvas.width !== Math.round(w * fit) || canvas.height !== Math.round(h * fit)) {
        canvas.width = Math.round(w * fit)
        canvas.height = Math.round(h * fit)
        rotation = null
      }
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      const result = await server.camera_frame({
        image: canvas.toDataURL("image/jpeg", 0.92).split(",")[1],
        level: Number(slider.value), count: count++, rotation
      })
      if (signal.aborted) return
      rotation = result.rotation
      view.src = "data:image/jpeg;base64," + result.image
      view.hidden = false
      note.textContent = result.note
      await new Promise(resolve => setTimeout(resolve, 150))
    }
  } catch (error) {
    if (!signal.aborted) {
      stop(video.srcObject ? "Processing stopped. Try again." :
        "Camera unavailable. Check browser access on localhost or HTTPS.")
    }
  }
}
