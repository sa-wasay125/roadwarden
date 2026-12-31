"""Turn docs/blog/post.md into docs/blog/index.html. Needs `pip install markdown`."""
from pathlib import Path

import markdown

D = Path(__file__).resolve().parents[1] / "docs/blog"
body = markdown.markdown((D / "post.md").read_text(encoding="utf-8"))
video = '<video controls playsinline preload="none" poster="../assets/video_poster.jpg" src="../assets/roadwarden_demo.mp4" aria-label="One-minute demo of RoadWarden, with captions and no sound"></video>'
body = body.replace("</em></p>", "</em></p>\n" + video, 1)
(D / "index.html").write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>1,334 false alarms, then 1: building RoadWarden</title>
<meta name="description" content="What I learned building a traffic-violation detector that knows when to stay quiet.">
<meta property="og:title" content="1,334 false alarms, then 1: building a traffic camera that knows when to stay quiet">
<meta property="og:description" content="What I learned building a traffic-violation detector that knows when to stay quiet.">
<meta property="og:image" content="https://sa-wasay125.github.io/roadwarden/assets/video_poster.jpg">
<meta name="twitter:card" content="summary_large_image">
<style>
:root{{color-scheme:dark}}
*{{box-sizing:border-box}}
body{{margin:0;background:#0b1220;color:#dbe5f3;font:18px/1.7 Inter,"Segoe UI",system-ui,sans-serif}}
nav,article{{max-width:720px;margin:0 auto;padding:24px 20px}}
nav{{display:flex;justify-content:space-between;font-size:16px}}
nav a:first-child{{font-weight:800;color:#fff;text-decoration:none}}
article{{padding-bottom:72px}}
h1{{font-size:clamp(30px,5.4vw,44px);line-height:1.15;letter-spacing:-.02em;color:#fff;margin:20px 0 12px;text-wrap:balance}}
h2{{font-size:26px;line-height:1.3;color:#fff;margin:48px 0 10px;text-wrap:balance}}
a{{color:#7cc4ff}}strong{{color:#fff}}
h1+p{{color:#a3b4cc}}
img,video{{display:block;width:100%;height:auto;border-radius:10px;margin:28px 0}}
video{{aspect-ratio:16/9;background:#000}}
li{{margin:8px 0}}
:focus-visible{{outline:3px solid #fff;outline-offset:3px}}
</style>
</head>
<body>
<nav><a href="../">RoadWarden</a><a href="https://github.com/sa-wasay125/roadwarden">Code on GitHub</a></nav>
<article>
{body}
</article>
</body>
</html>
""", encoding="utf-8")
