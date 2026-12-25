"""Run from the project root using Python on Windows. No changes to T2 or T3."""
import argparse
import csv
from pathlib import Path
import random
import string
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ar_wordsearch.vision.grid_detection import detect_grid
from ar_wordsearch.vision.templates import generate_templates
from ar_wordsearch.vision.cell_extraction import extract_cells
from ar_wordsearch.vision.letter_recognition import recognize_grid
from ar_wordsearch.solver.pipeline import solve_grid


def paths(board, word):
    """Independent reference from straight slices of the generated character grid."""
    h, w = board.shape
    for r, c in np.ndindex(h, w):
        if board[r, c] != word[0]:
            continue
        for dy, dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)):
            cells = [(r+i*dy, c+i*dx) for i in range(len(word))]
            if all(0 <= y < h and 0 <= x < w for y,x in cells):
                if ''.join(board[p] for p in cells) == word:
                    yield cells


def puzzle(rng, shape):
    bank = rng.sample("BRIDGE FLUTE WINDOW ORANGE RIVER JAZZ QUEST BASKET GREEN SILVER WATER "
                      "TUNNEL STONE LIGHT BIRD CLOUD TRAIN FROST BROWN PIANO".split(), 6)
    for _ in range(100):
        board = np.full(shape, "", dtype="U1")
        for word in bank[:5]:
            for _ in range(300):
                r,c = (rng.randrange(n) for n in shape)
                dy,dx = rng.choice([(y,x) for y,x in np.ndindex(3,3) if (y,x)!=(1,1)])
                cells = [(r+i*(dy-1),c+i*(dx-1)) for i in range(len(word))]
                if all(0<=y<shape[0] and 0<=x<shape[1] and board[y,x] in ("",ch)
                       for (y,x),ch in zip(cells,word)):
                    for pos,ch in zip(cells,word):
                        board[pos] = ch
                    break
        for pos in zip(*np.where(board=="")):
            board[pos] = rng.choice(string.ascii_uppercase)
        if [len(list(paths(board,w))) for w in bank] == [1,1,1,1,1,0]:
            rng.shuffle(bank)
            return board, bank
    raise RuntimeError("Unable to place words")


def render(board, font, ruled, tilted):
    h,w = board.shape
    step = 36
    width,height = w*step,h*step
    im = Image.new("RGB",(1280,720),"white")
    draw = ImageDraw.Draw(im)
    x,y = (1280-width)//2,(720-height)//2
    draw.rectangle((x,y,x+width,y+height),outline="black",width=4)
    if ruled:
        for i in range(1,w):
            draw.line((x+i*step,y,x+i*step,y+height),fill="black")
        for i in range(1,h):
            draw.line((x,y+i*step,x+width,y+i*step),fill="black")
    for r,c in np.ndindex(h,w):
        draw.text((x+(c+.5)*step,y+(r+.5)*step),board[r,c],font=font,anchor="mm",fill="black")
    frame = np.array(im)
    if tilted:
        src = np.float32([[0,0],[1279,0],[1279,719],[0,719]])
        dst = np.float32([[75,33],[1210,3],[1260,680],[10,708]])
        frame = cv.warpPerspective(frame,cv.getPerspectiveTransform(src,dst),(1280,720),
                                   borderValue=(215,)*3)
        frame = (frame*np.linspace(.42,1,1280)[None,:,None]).astype(np.uint8)
    return frame


def measure(frame, board, words, templates):
    grid,_ = detect_grid(frame)
    shape = None if grid is None else (grid["rows"],grid["cols"])
    row = dict(detected=str(shape), size_ok=int(shape==board.shape), cells=board.size,
               baseline="", enhanced="", rotation="", exact=0, uncertain=0, false_paths=0)
    if shape != board.shape:
        return row
    # These inputs are upright. Measure the reader separately, even on unresolved rotations.
    patches = extract_cells(grid)
    solution = solve_grid(grid,templates,words)
    for mode in ("baseline","enhanced"):
        reading = (solution["reading"] if mode=="enhanced" and solution["rotation_ccw"]==0
                   else recognize_grid(patches,templates,mode=mode))
        row[mode] = int((reading["letters"]==board).sum())
    row["rotation"] = str(solution["rotation_ccw"])
    for hit in solution["hits"]:
        actual = list(paths(board,hit["word"]))
        valid = [m["source_cells"] in actual for m in hit["matches"]]
        row["false_paths"] += valid.count(False)
        if any(valid):
            row[hit["status"]] += 1
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=41873)
    parser.add_argument("--fonts",type=Path,default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    rng = random.Random(args.seed)
    templates = generate_templates()
    output = ROOT / "notebooks/results" / f"generalization_{args.seed}.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w",newline="",encoding="utf-8") as stream:
        writer = None
        for shape in [(8,8),(9,13),(16,16)]:
            board,words = puzzle(rng,shape)
            for filename in ["arial.ttf","times.ttf","calibrib.ttf","consola.ttf"]:
                font = ImageFont.truetype(str(args.fonts/filename),24)
                for tilted,ruled in [(False,False),(False,True),(True,False)]:
                    frame = render(board,font,ruled,tilted)
                    result = measure(frame,board,words,templates)
                    data = dict(shape=str(shape),font=filename,ruled=int(ruled),tilt_shadow=int(tilted),
                                words=" ".join(words),truth="/".join(map("".join,board)),**result)
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=data)
                        writer.writeheader()
                    writer.writerow(data)
                    stream.flush()
            print(shape,flush=True)
