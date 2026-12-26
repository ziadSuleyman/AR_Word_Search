from pathlib import Path
import argparse
import cv2
import numpy as np
from time import perf_counter
from datetime import datetime
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor


from ar_wordsearch.io.word_loader import load_words
from ar_wordsearch.tracking.board_reader import BoardReader
from ar_wordsearch.tracking.tracking_manager import TrackingSession
from ar_wordsearch.tracking.homography import rectify_tracked_grid
from ar_wordsearch.vision.templates import generate_templates
from ar_wordsearch.ar.overlay import WordOverlay, PathMemory, draw_status
from ar_wordsearch.ar.projection import PoseSmoother, tracked_inverse, project_overlay
from ar_wordsearch.ar.occlusion import OcclusionMask

from ar_wordsearch.vision.templates import generate_print_templates
from ar_wordsearch.vision.letter_recognition import PreparedFusion

def live_ar(source=0, word_file='words.txt', blur_threshold=400, *, display=True, limit=None, debug=False, mirror=False, snapshot_dir="data/snapshots"):
    first = Path(word_file).expanduser().resolve()
    folder = first.parent
    load_words(first)
    files = [first] + [p for p in sorted(folder.glob('*.txt')) if p.resolve()!=first]
    index = 0
    memory = PathMemory()
    bank = generate_templates()
    fusion = PreparedFusion(generate_print_templates())
    def new_reader():
        return BoardReader(bank,load_words(files[index]),mode="batch", threshold=blur_threshold, adaptive=True, continuous=True, fusion=fusion)

    tracker, reader = TrackingSession(), new_reader()
    smooth, painter = PoseSmoother(), WordOverlay()
    layer = detector = future = owner = None
    use_mask = use_smooth = True
    method = 'waiting'
    samples, recent, counts = [], deque(maxlen=30), Counter()
    delays, scores, quality = [], [], []
    complete, profile = [], {}
    all_seen = False
    losses, sizes = Counter(), Counter()
    details = ''
    status, title = 'SEARCH', 'AR Word Search'
    best = None
    shown = ()
    locked = None
    pool = ThreadPoolExecutor(max_workers=1)
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open source. Close other camera apps or try index 1.')
        if isinstance(source,int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        print('Source size',int(cap.get(3)),int(cap.get(4)))
        if display:
            cv2.namedWindow(title,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title,960,540)
        while limit is None or len(samples)<limit:
            start = perf_counter()
            ok, frame = cap.read()
            if not ok:
                if isinstance(source,int): raise RuntimeError('Camera stopped returning frames')
                break
            info = tracker.process(frame)
            canvas = frame.copy()
            mask = None
            lost_now = locked is not None and not info['success']
            if not info['success']:
                if locked is not None:
                    counts['losses'] += 1
                    losses[info['tracking_info'].get('reason','unknown')] += 1
                    reader = new_reader()
                    smooth.reset()
                locked = layer = detector = None
                status = 'SEARCH'
            else:
                if locked is None:
                    shown = ()
                    memory.reset()
                    locked = start
                    all_seen = False
                    size = f"{tracker.grid['rows']}x{tracker.grid['cols']}"
                    sizes[size] += 1
                    method = 'waiting'
                    details = size
                    counts['locks'] += 1
                    status = 'READ'
                corners = info['corners']
                if future is not None and (future.done() or not display):
                    event,vote = future.result()
                    future = None
                    if owner is reader:
                        counts[event] += 1
                        for metric, duration in reader.last_times.items():
                            profile.setdefault(metric,[]).append(duration*1000)
                        counts['fusion_reads' if reader.prefer_fusion else 'batch_reads'] += int(vote is not None)
                        method = 'Fusion' if reader.prefer_fusion else 'Batch'
                        scores.append(reader.score)
                        quality.append(reader.focus.score)
                        counts['legacy_rejected'] += int(reader.score < blur_threshold)
                        counts['passed_focus'] += int(event != 'blurred')
                        progress = len(reader.votes.readings) if vote is None else vote['frames']
                        details = (f'{size} Lap {reader.score:.0f}/{blur_threshold} (old) '
                                   f'Edge {reader.focus.score:.2f}/{reader.focus.limit:.2f} '
                                   f'Window {progress}/{reader.votes.window}')
                        if vote is not None:
                            reliable = vote['reliable']
                            details += f' OK {reliable.sum()}/{reliable.size}'
                            counts['best_reliable_pct'] = max(counts['best_reliable_pct'], round(float(reliable.mean()*100),1))
                            if vote['frames'] >= reader.votes.required_frames and (best is None or reliable.mean()>best['reliable'].mean()):
                                best = vote
                        if vote is not None:
                            counts['retry_cells'] += reader.retried
                            counts['reselected_cells'] += reader.recovered
                        if event == 'recheck':
                            memory.reset()
                            layer = detector = None
                            shown = ()
                            smooth.reset()
                            locked = start
                            all_seen = False
                        if vote is not None or event == 'recheck':
                            found = tuple((h['word'],h['status']) for h in reader.hits if h['found'])
                            if found != shown:
                                print(files[index].stem, event, found)
                            shown = found
                            stamp = round(perf_counter()-locked,2)
                            if len(found)==len(reader.words) and not all_seen:
                                complete.append(stamp)
                                all_seen = True
                            visible_hits = memory.update(reader.hits, vote, perf_counter())
                            if any(h["found"] for h in visible_hits):
                                if detector is None:
                                    detector = OcclusionMask(aligned['warped'],aligned['rows'],aligned['cols'])
                                    delays.append(stamp)
                                layer = painter.render(tracker.grid,visible_hits)
                            else:
                                layer = None
                        if layer is None:
                            status = 'READ '+event
                if memory.expiry is not None and perf_counter() >= memory.expiry:
                    visible_hits = memory.visible(perf_counter())
                    if any(h['found'] for h in visible_hits):
                        layer = painter.render(tracker.grid,visible_hits)
                    else:
                        layer = None
                        status = 'READ refresh'
                # Collect evidence sooner while some paths are missing.
                incomplete = len(shown) < len(reader.words)
                interval = 3 if incomplete else 10
                if future is None and (layer is None or len(samples)%interval==0):
                    aligned = rectify_tracked_grid(frame,tracker.grid,corners)
                    owner = reader
                    future = pool.submit(owner.process,aligned)
                pose = smooth.update(corners) if use_smooth else corners
                if layer is None:
                    cv2.polylines(canvas,[np.int32(corners)],True,(0,220,50),2)
                else:
                    held = sum(h["status"]=="held" for h in visible_hits)
                    counts["held_frames"] += int(held > 0)
                    status = f'TRACK {len(shown)}/{len(reader.words)} held {held} ?{sum(t=="uncertain" for _,t in shown)}'
                    inverse = tracked_inverse(tracker.grid,pose)
                    visible = layer
                    if use_mask:
                        mask = detector.detect(frame,inverse)
                        visible = layer.copy()
                        visible[:,:,3][mask>0] = 0
                    canvas = project_overlay(frame,visible,inverse)
                    counts['projected'] += 1
            key = -1
            fps = len(recent)/sum(recent) if recent else 0
            state = 'LOST' if lost_now else ('LOCK' if locked==start else status.split()[0])
            diagnostic = []
            if debug:
                diagnostic = [f'{files[index].stem} | {method} | {status}' if locked else
                              str(info['tracking_info'].get('reason','Searching')),
                              details if locked else 'Waiting for a grid',
                              f'O mask {use_mask}   M smooth {use_smooth}   W list   R reset   S save   D close']
            hud_corners = info['corners']
            if mirror:
                canvas = cv2.flip(canvas, 1)
                if hud_corners is not None:
                    hud_corners = hud_corners.copy()
                    hud_corners[:, 0] = canvas.shape[1] - 1 - hud_corners[:, 0]
            draw_status(canvas,reader.words,visible_hits if layer is not None else [],
                        painter.colors,state,fps,corners=hud_corners,
                        debug_lines=diagnostic,mask=mask)
            if display:
                cv2.imshow(title,canvas)
                delay = 1
                if not isinstance(source,int) and cap.get(cv2.CAP_PROP_FPS)>0:
                    delay = max(1, round(1000*(1/cap.get(cv2.CAP_PROP_FPS) - (perf_counter()-start))))
                key = cv2.waitKey(delay)&255
                if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: key=27
            dt = perf_counter()-start
            samples.append(dt)
            recent.append(dt)
            if key in (27,ord('q'),ord('Q')): break
            action = chr(key).lower() if key>=0 else ''
            if action=='d': debug = not debug
            if action=='o': use_mask = not use_mask
            if action=='m':
                use_smooth = not use_smooth
                smooth.reset()
            if action in ('r','w'):
                if action=='w':
                    for offset in range(1,len(files)+1):
                        candidate = (index+offset)%len(files)
                        try:
                            load_words(files[candidate])
                        except (OSError,ValueError):
                            continue
                        index = candidate
                        break
                tracker,reader = TrackingSession(),new_reader()
                locked = layer = detector = None
                smooth.reset()
                counts['resets'] += 1
            if action=='s':
                dest = Path(snapshot_dir)/datetime.now().strftime('ar_%Y%m%d_%H%M%S_%f.jpg')
                dest.parent.mkdir(exist_ok=True,parents=True)
                print(dest if cv2.imwrite(str(dest),canvas) else 'Snapshot failed')
    finally:
        cap.release()
        if display:
            try: cv2.destroyWindow(title)
            except cv2.error: pass
        pool.shutdown(wait=True,cancel_futures=True)
    def summary(values):
        if not values: return {}
        return {key:round(float(fn(values)),2) for key,fn in
                [('min',np.min),('median',np.median),('mean',np.mean),('max',np.max)]}
    print('Laplacian',summary(scores),'Cell edges',summary(quality))
    print('Grid locks',dict(sizes),'Loss reasons',dict(losses))
    if best is not None:
        print('Best vote in reading order, ? = unreliable')
        for row in np.where(best['reliable'],best['letters'],'?'):
            print(''.join(row))
        for pos in list(zip(*np.where(~best['reliable'])))[:12]:
            print(tuple(map(int,pos)), 'support',best['support'][pos],
                  'agreement',round(best['agreement'][pos],2),
                  [(o['letter'],round(o['score'],2)) for o in best['candidates'][pos]])
    print('Median stage ms', {k:round(float(np.median(v)),2) for k,v in profile.items()})
    if not samples:
        raise RuntimeError("No video frames decoded")
    return dict(throughput_fps=round(len(samples)/sum(samples),2), seconds_to_all=complete,frames=len(samples), median_fps=round(float(1/np.median(samples)),2) if samples else 0,
                seconds_from_lock=delays, **counts)


def arabic_image(source, word_file, *, display=True):
    from ar_wordsearch.arabic.pipeline import ArabicWordSearchPipeline

    path = Path(source).expanduser().resolve()
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}:
        raise ValueError("Arabic mode requires a still image via --source")
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    lines = word_file.expanduser().read_text(encoding="utf-8-sig").splitlines()
    words = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
    roots = (Path.cwd(), *path.parents, *Path(__file__).resolve().parents)
    folder = next((p / "data/ground_truth" for p in roots
                   if (p / "data/ground_truth/arabic_character_rules.json").is_file()), None)
    if folder is None:
        raise ValueError("Arabic references missing. Run from the project root.")
    reader = ArabicWordSearchPipeline(folder / "arabic_body_reference.npz",
                                      folder / "arabic_character_rules.json")
    result = reader.process(image, words)
    hits = result["words"]
    found = sum(bool(matches) for matches in hits.values())
    height, width = image.shape[:2]
    thickness = max(2, round(0.55 * min(height/result["rows"], width/result["columns"])))
    overlay = image.copy()
    for i, (word, matches) in enumerate(hits.items()):
        print(f"{word}: {len(matches)}", [(m["start"], m["end"]) for m in matches])
        color = cv2.cvtColor(np.uint8([[[i * 67 % 180, 215, 245]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        for match in matches:
            cv2.line(overlay, match["start_pixel"], match["end_pixel"], color, thickness, cv2.LINE_AA)
    canvas = cv2.addWeighted(image, 0.58, overlay, 0.42, 0)
    summary = f'{result["rows"]} x {result["columns"]} | Found {found}/{len(hits)}'
    if display:
        scale = min(1.0, 1200 / width, 720 / height)
        preview = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        title = f"Arabic Word Search | {summary} | Press any key to close"
        cv2.imshow(title, preview)
        try:
            while cv2.waitKey(50) < 0 and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) > 0:
                pass
        finally:
            cv2.destroyAllWindows()
    return summary


def main():
    parser = argparse.ArgumentParser(description="Live AR word search")
    parser.add_argument("--language", choices=("en", "ar"), default="en", help="English live AR or Arabic image")
    parser.add_argument("--source", default="0", help="Camera index or video (en), still image (ar)")
    parser.add_argument("--words", required=True, type=Path, help="UTF-8 word list, one per line (5-10 for English)")
    parser.add_argument("--debug", action="store_true", help="Show tracking and mask diagnostics")
    parser.add_argument("--mirror", action="store_true", help="Mirror camera and highlights before drawing text")
    parser.add_argument("--headless", action="store_true", help="Evaluate a video or Arabic image without a window")
    args = parser.parse_args()
    if args.language == "ar":
        if args.debug or args.mirror:
            parser.error("--debug and --mirror apply to English live AR only")
        try:
            print(arabic_image(args.source, args.words, display=not args.headless))
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            parser.error(str(error))
        return
    source = int(args.source) if args.source.isdecimal() else args.source
    if args.headless and isinstance(source, int):
        parser.error("--headless requires a video path")
    try:
        stats = live_ar(source, args.words, debug=args.debug, mirror=args.mirror,
                        display=not args.headless)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.error(str(error))
    print(stats)


if __name__ == "__main__":
    main()
