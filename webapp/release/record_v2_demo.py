"""Record the actual React/FastAPI app with a real Intel test image."""
import csv,json,os,subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path(os.environ["ARTIFACT_ROOT"]).resolve(); data=Path(os.environ["INTEL_ROOT"]).resolve()
with (root/"v2-cnn-frozen/data_manifest.csv").open(newline="",encoding="utf-8") as f:
 row=next(x for x in csv.DictReader(f) if x["split"]=="test" and x["label"]=="forest")
image=(data/row["filepath"]).resolve()
if not image.is_file(): raise FileNotFoundError(image)
out=Path("delivery/demo"); out.mkdir(parents=True,exist_ok=True); raw=out/"raw"; raw.mkdir(exist_ok=True)
with sync_playwright() as pw:
 browser=pw.chromium.launch()
 context=browser.new_context(viewport={"width":1440,"height":1000},record_video_dir=str(raw),record_video_size={"width":1440,"height":1000},accept_downloads=True)
 page=context.new_page(); page.goto("http://127.0.0.1:8000",wait_until="networkidle",timeout=120000)
 expect(page.get_by_text("État moteur : CNN + REINFORCE",exact=True)).to_be_visible(timeout=180000)
 page.screenshot(path=str(out/"01-dashboard.png"))
 page.wait_for_timeout(3500)
 page.get_by_role("button",name="Historique").click()
 expect(page.get_by_role("button",name="Créer un espace privé")).to_be_visible()
 page.get_by_role("button",name="Créer un espace privé").click()
 expect(page.get_by_text("Clé de récupération privée",exact=True)).to_be_visible()
 page.wait_for_timeout(2500)
 page.get_by_role("button",name="Analyse").click()
 page.locator('input[type="file"][accept^="image/"]').set_input_files(str(image))
 # Observe actual rendered ROI windows while the NDJSON stream is being presented.
 page.evaluate("""() => {
   window.__renderedRoi = [];
   const capture = () => {
     const crop = document.querySelector('[data-testid="region-crop"]');
     const value = crop?.getAttribute('data-window');
     if (value) window.__renderedRoi.push(JSON.parse(value));
   };
   window.__roiObserver = new MutationObserver(capture);
   window.__roiObserver.observe(document.body, {subtree:true, childList:true, attributes:true, attributeFilter:['data-window']});
 }""")
 with page.expect_response(lambda response: response.url.endswith("/api/analyze/live") and response.request.method=="POST", timeout=180000) as stream_response:
  page.get_by_role("button",name="Analyser").click(timeout=30000)
 response=stream_response.value
 assert response.ok, f"Live inference failed: {response.status}"
 expect(page.get_by_text("Probabilités par classe",exact=True)).to_be_visible(timeout=180000)
 expect(page.get_by_text("Historique enregistré.",exact=True)).to_be_visible(timeout=30000)
 event_rows=[json.loads(line) for line in response.text().splitlines() if line.strip()]
 assert event_rows[0]["type"]=="started" and event_rows[-1]["type"]=="complete"
 live_frames=[event["frame"] for event in event_rows if event["type"]=="frame"]
 assert live_frames and live_frames==event_rows[-1]["analysis"]["result"]["trajectory"]
 expect(page.locator(".timeline li")).to_have_count(len(live_frames))
 expect(page.get_by_test_id("original-view")).to_be_visible()
 expect(page.get_by_test_id("focused-view")).to_be_visible()
 crop=page.get_by_test_id("region-crop")
 expect(crop).to_be_visible()
 final_window=event_rows[-1]["analysis"]["result"]["final_window"]
 assert json.loads(crop.get_attribute("data-window"))==final_window, "Displayed crop differs from final ROI"
 rendered=page.evaluate("() => { window.__roiObserver.disconnect(); return window.__renderedRoi; }")
 for frame in live_frames:
  assert frame["window_xyxy"] in rendered, f"Real frame never rendered: {frame}"
 assert page.get_by_test_id("original-view").locator("img").get_attribute("src")==crop.locator("img").get_attribute("src")
 (out/"demo-rendered-roi.json").write_text(json.dumps(rendered,indent=2),encoding="utf-8")
 (out/"demo-live-events.json").write_text(json.dumps(event_rows,indent=2),encoding="utf-8")
 page.screenshot(path=str(out/"02-analysis.png"))
 page.wait_for_timeout(2000)
 playback=page.get_by_role("button",name="Lecture",exact=True)
 if playback.is_visible():
  playback.click()
  page.wait_for_timeout(5000)
  pause=page.get_by_role("button",name="Pause",exact=True)
  if pause.is_visible(): pause.click()
 with page.expect_download() as dl: page.get_by_role("link",name="Exporter JSON").click()
 dl.value.save_as(out/"demo-analysis.json")
 # A curated image can be chosen from Analyse without uploading a local file.
 gallery_image=page.get_by_test_id("analysis-gallery-image").first
 expect(gallery_image).to_be_enabled(timeout=30000)
 gallery_image.click()
 expect(gallery_image).to_have_attribute("aria-pressed","true",timeout=30000)
 expect(page.get_by_role("button",name="Analyser")).to_be_enabled()
 page.screenshot(path=str(out/"07-analysis-gallery.png"))
 with page.expect_response(lambda response: response.url.endswith("/api/analyze/live") and response.request.method=="POST", timeout=180000) as gallery_stream:
  page.get_by_role("button",name="Analyser").click()
 assert gallery_stream.value.ok
 expect(page.get_by_text("Probabilités par classe",exact=True)).to_be_visible(timeout=180000)
 gallery_events=[json.loads(line) for line in gallery_stream.value.text().splitlines() if line.strip()]
 assert gallery_events[0]["type"]=="started" and gallery_events[-1]["type"]=="complete"
 assert gallery_events[-1]["analysis"]["result"]["focused"]
 page.get_by_role("button",name="Simulation").click()
 expect(page.get_by_test_id("simulation-launch")).to_be_enabled(timeout=30000)
 page.locator(".sim-thumb").nth(1).click()
 # Default: two curated scenes, original + blur + bright. Observe the actual HTTP responses,
 # and assert the resulting UI evidence matches the server inference records.
 sim_events=[]
 def track_sim(response):
  if response.url.endswith("/api/analyze/live") and response.request.method=="POST":
   sim_events.append(response)
 page.on("response",track_sim)
 # Capture actual UI-driven stage transitions, without scrolling from the test.
 page.evaluate("""() => {window.__directorTrace=[]; window.addEventListener('scenefocus:follow',e=>{const d=e.detail; setTimeout(()=>{const t=Array.from(document.querySelectorAll(d.selector)).find(x=>x.getClientRects().length); const modal=document.querySelector('.supervision-mode'); const cursor=document.querySelector('[data-testid=director-pointer]'); window.__directorTrace.push({selector:d.selector,label:d.label,scrollY:window.scrollY,modalY:modal?.scrollTop??0,top:t?.getBoundingClientRect().top??null,cursor:!!cursor})},500)})}""")
 page.get_by_test_id("simulation-cinematic").click()
 expect(page.get_by_test_id("simulation-console")).to_have_class("sim-console supervision-mode")
 expect(page.get_by_test_id("simulation-completed")).to_have_text("6",timeout=180000)
 expect(page.get_by_test_id("simulation-row")).to_have_count(6,timeout=30000)
 expect(page.get_by_test_id("simulation-launch")).to_be_enabled(timeout=30000)
 expect(page.get_by_test_id("director-pointer")).to_be_visible()
 page.wait_for_timeout(800)
 trace = page.evaluate("window.__directorTrace")
 assert any("sim-roi" in e["selector"] for e in trace), trace
 assert any("sim-results" in e["selector"] and e["modalY"]>0 for e in trace), trace
 assert any(e["cursor"] for e in trace), trace
 page.screenshot(path=str(out/"06-supervision.png"))
 # Verify actual rendered dark chart contrast (WCAG luminance) and enlarged stage.
 chart=page.locator(".sim-charts > div").first
 contrast=chart.evaluate("""el=>{const rgb=s=>s.match(/\d+(?:\.\d+)?/g).slice(0,3).map(Number).map(v=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4});const lum=s=>rgb(s).reduce((a,v,i)=>a+v*[.2126,.7152,.0722][i],0);const a=lum(getComputedStyle(el).backgroundColor),b=lum(getComputedStyle(el.querySelector('h4')).color);return (Math.max(a,b)+.05)/(Math.min(a,b)+.05)}""")
 assert contrast>=4.5, f"Dark charts contrast {contrast}"
 assert page.locator(".sim-stage").bounding_box()["width"]>page.viewport_size["width"]*.8
 page.keyboard.press("Escape")
 expect(page.get_by_test_id("simulation-console")).to_have_class("sim-console")
 assert len(sim_events)==6 and all(r.ok for r in sim_events)
 with page.expect_download() as sim_download: page.get_by_role("link",name="Exporter les résultats").click()
 sim_download.value.save_as(out/"demo-simulation.json")
 simulation=json.loads((out/"demo-simulation.json").read_text(encoding="utf-8"))
 assert [r["scenario"]["id"] for r in simulation]==["original","blur","bright"]*2
 assert len({r["image"]["id"] for r in simulation})==2
 for trial,resp in zip(simulation,sim_events):
  ev=[json.loads(line) for line in resp.text().splitlines() if line.strip()]
  assert ev[0]["type"]=="started" and ev[-1]["type"]=="complete"
  assert ev[-1]["analysis"]==trial["analysis"] and trial["analysis"]["result"]["focused"]
 # Scrub the actual final trial backwards and forwards without another inference.
 timeline=page.get_by_role("slider",name="Étape de relecture")
 timeline.focus()
 timeline.press("Home")
 first=simulation[-1]["analysis"]["result"]["trajectory"][0]["window_xyxy"]
 expect(page.get_by_test_id("simulation-roi")).to_have_attribute("data-window",json.dumps(first,separators=(",",":")))
 expect(page.get_by_test_id("simulation-crop")).to_have_attribute("data-window",json.dumps(first,separators=(",",":")))
 width=simulation[-1]["analysis"]["width"]
 expect(page.get_by_test_id("simulation-zoom")).to_have_text(f"{width/(first[2]-first[0]):.2f}×")
 timeline.press("End")
 final=simulation[-1]["analysis"]["result"]["final_window"]
 expect(page.get_by_test_id("simulation-crop")).to_have_attribute("data-window",json.dumps(final,separators=(",",":")))
 expect(page.get_by_test_id("simulation-zoom")).to_have_text(f"{width/(final[2]-final[0]):.2f}×")
 assert len(sim_events)==6
 page.get_by_test_id("simulation-replay").click()
 page.wait_for_timeout(2500)
 page.screenshot(path=str(out/"05-simulation.png"),full_page=True)
 bad=context.request.post("http://127.0.0.1:8000/api/analyze/live",multipart={"file":{"name":"invalid.jpg","mimeType":"image/jpeg","buffer":b"not an image"},"steps":"10","threshold":"0.6"})
 assert bad.status==400, f"Corrupted file expected HTTP 400, got {bad.status}"
 page.wait_for_timeout(2500)
 page.remove_listener("response",track_sim)
 page.get_by_role("button",name="Dashboard").click()
 expect(page.get_by_text("Distribution des scènes",exact=True)).to_be_visible()
 page.screenshot(path=str(out/"01-dashboard.png"))
 page.wait_for_timeout(1500)
 page.get_by_role("button",name="Historique").click()
 expect(page.get_by_text("Historique privé",exact=True)).to_be_visible()
 with page.expect_download() as dl: page.get_by_role("link",name="Exporter CSV").click()
 dl.value.save_as(out/"demo-history.csv")
 page.screenshot(path=str(out/"03-history.png"))
 page.wait_for_timeout(4000)
 page.get_by_role("button",name="Laboratoire").click()
 expect(page.get_by_text("Laboratoire scientifique R4",exact=True)).to_be_visible(timeout=30000)
 seed_select=page.get_by_role("combobox",name="Seed")
 expect(seed_select).to_be_visible(timeout=30000)
 for seed in (42,43,44):
  seed_select.select_option(f"seed_{seed}")
  expect(seed_select).to_have_value(f"seed_{seed}")
  expect(page.get_by_role("table").get_by_role("row").nth(1)).to_be_visible()
  page.wait_for_timeout(1500)
 page.screenshot(path=str(out/"04-science.png"))
 page.wait_for_timeout(2500)
 # The global command room performs real sequential simulation, image and video inference.
 auto_responses=[]
 def track_auto(response):
  if response.url.endswith("/api/analyze/live") and response.request.method=="POST": auto_responses.append(response)
 page.on("response",track_auto)
 page.get_by_test_id("global-supervision-toggle").click()
 expect(page.get_by_text("Supervision intégrée",exact=True)).to_be_visible()
 expect(page.get_by_test_id("dashboard-enhanced")).to_be_visible()
 catalog_path=Path("webapp/frontend/dist/videos/real-video-provenance.json")
 real_catalog=json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.is_file() else []
 expect(page.get_by_test_id("video-bank-clip")).to_have_count(3+len(real_catalog))
 # Verify each actual clip is decodable from the same origin; archive provenance and bytes.
 import hashlib,shutil
 for i,clip in enumerate(real_catalog):
  file=Path("webapp/frontend/dist")/clip["url"].lstrip("/")
  assert hashlib.sha256(file.read_bytes()).hexdigest()==clip["sha256"]
  page.get_by_test_id("video-bank-clip").nth(i).click()
  expect(page.get_by_test_id("video-player")).to_have_attribute("src",clip["url"])
  page.wait_for_function("() => {const v=document.querySelector('[data-testid=video-player]');return v && v.readyState>=1 && v.duration>0 && v.videoWidth>0}",timeout=30000)
  shutil.copyfile(file,out/file.name)
 if catalog_path.is_file(): shutil.copyfile(catalog_path,out/catalog_path.name)
 page.evaluate("window.__directorTrace=[]")
 page.get_by_test_id("global-auto-launch").click()
 expect(page.get_by_text("Démonstration terminée : 6 simulations, 1 analyse et 3 images vidéo",exact=True)).to_be_visible(timeout=240000)
 expect(page.get_by_test_id("video-completed")).to_have_text("3")
 expect(page.get_by_test_id("video-result-row")).to_have_count(3)
 expect(page.get_by_test_id("video-roi")).to_be_visible()
 assert len(auto_responses)==10 and all(r.ok for r in auto_responses),f"Expected 10 actual requests, got {len(auto_responses)}"
 for r in auto_responses:
  events=[json.loads(line) for line in r.text().splitlines() if line.strip()]
  assert events[0]["type"]=="started" and events[-1]["type"]=="complete" and events[-1]["analysis"]["result"]["focused"]
 page.wait_for_timeout(900)
 director_trace=page.evaluate("window.__directorTrace")
 for target in ("sim-results","result-deck","video-results","dash-kpis"):
  assert any(target in row["selector"] and row["cursor"] for row in director_trace), (target,director_trace)
 assert max(row["scrollY"] for row in director_trace)-min(row["scrollY"] for row in director_trace)>200, director_trace
 (out/"demo-screen-director.json").write_text(json.dumps(director_trace,indent=2),encoding="utf-8")
 page.locator("#supervision-simulation .sim-stage").scroll_into_view_if_needed()
 page.screenshot(path=str(out/"08-global-supervision.png"))
 page.get_by_test_id("video-roi").scroll_into_view_if_needed()
 page.screenshot(path=str(out/"09-video-analysis.png"))
 with page.expect_download() as video_download:
  page.get_by_test_id("video-studio").get_by_role("button",name="Exporter JSON").click()
 video_download.value.save_as(out/"demo-video-observations.json")
 observations=json.loads((out/"demo-video-observations.json").read_text(encoding="utf-8"))
 assert len(observations["frames"])==3
 if real_catalog: assert observations["source"]["sha256"]==real_catalog[0]["sha256"], "Automatic mode must analyse real footage when available"
 assert [x["timestamp_seconds"] for x in observations["frames"]]==sorted({x["timestamp_seconds"] for x in observations["frames"]})
 for frame,resp in zip(observations["frames"],auto_responses[-3:]):
  server=json.loads(resp.text().strip().splitlines()[-1])["analysis"]
  assert frame["analysis"]["result"]==server["result"]
 page.remove_listener("response",track_auto)
 page.wait_for_timeout(1500)
 video=page.video; context.close(); raw_video=Path(video.path()); browser.close()
mp4=out/"SceneFocus_AI_Demonstration.mp4"
subprocess.run(["ffmpeg","-y","-i",str(raw_video),"-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","23","-movflags","+faststart",str(mp4)],check=True)
duration=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(mp4)],text=True))
if duration<20 or mp4.stat().st_size<100000: raise RuntimeError("Demo video unexpectedly short or empty")
analysis=json.loads((out/"demo-analysis.json").read_text(encoding="utf-8"))
if analysis.get("persisted") is not True or not analysis.get("result",{}).get("focused"): raise RuntimeError("Demo did not exercise real REINFORCE and PostgreSQL persistence")
(out/"video_provenance.json").write_text(json.dumps({"scope":"actual React/TypeScript + FastAPI browser recording","image_path":row["filepath"],"split":"official test","database":"PostgreSQL","real_inference":True,"rl_policy":True,"duration_seconds":duration,"audio":"none","transport":"live NDJSON","live_frame_count":len(live_frames),"visual_comparison":True,"rendered_roi_windows":len(rendered),"automatic_simulation":True,"analysis_gallery_verified":True,"supervision_mode":True,"real_roi_replay_verified":True,"simulation_cases":len(simulation),"global_supervision_verified":True,"video_samples_verified":len(observations["frames"]),"video_source":observations["source"],"licensed_real_clips":len(real_catalog),"chart_contrast_ratio":contrast},indent=2),encoding="utf-8")
print(f"Demo written: {mp4} ({duration:.1f}s)")
