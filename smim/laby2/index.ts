import { serve } from "bun";

serve({
  port: 3000,
  async fetch(req) {
    const url = new URL(req.url);

    if (url.pathname === "/") {
      return new Response(await Bun.file("Z7_WebAudioAPI1.html").text(), {
        headers: { "Content-Type": "text/html" },
      });
    }

    const audioFile = 'vlog-beat-background-349853.mp3'

    if (url.pathname === '/' + audioFile) {
      const file = Bun.file(audioFile);
      return new Response(file, {
        headers: {
          "Content-Type": "audio/mpeg",
          "Accept-Ranges": "bytes",
        },
      });
    }

    return new Response("Not found", { status: 404 });
  },
});