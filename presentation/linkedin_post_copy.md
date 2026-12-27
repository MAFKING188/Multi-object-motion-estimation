# LinkedIn post copy — Multi-Object Motion Estimation

**Document to upload:** `linkedin_carousel_9slides.pdf` (9 slides, 4:5, 1080×1350)

---

## Ready-to-post message

Give this pipeline a short fixed-camera clip, and it finds the moving objects and returns one motion vector per object, per frame pair.

No OpenCV. No pretrained model. No labels. Just Python, NumPy, SciPy and Pillow.

How it is built:

• Locate: a temporal median over 20 frames gives an empty background; pixels that differ from it by more than 30 grey levels become a mask, and connected components turn that mask into objects.
• Measure: a hand-written Horn–Schunck solver estimates dense optical flow on a 4-level pyramid, so large displacements are handled coarse-to-fine. On the fastest walker, single-scale flow gives u = −1.85 px/frame; four levels recover u = −10.67 px/frame.
• Summarise: the median flow inside each component becomes one robust (u, v) vector per object, in pixels per frame.

What it produced on two benchmark clips:

• Street: 8 pedestrians, 7 detected components, fastest walker at 11.27 px/frame.
• Highway: 5 cars, one entering the frame; among the 4 complete cars, the nearest moves 7.1× faster vertically than the far car.
• Across 38 frame pairs (19 per clip): 195 object rows, background motion under 0.1 px/frame, and 9 acceptance tests passing.

Limits I ran into along the way: touching walkers merge into one component, a car cut by the frame edge splits into fragments, constants are fixed for both resolutions, and there is no tracking across pairs. With no ground-truth motion labels, validation relies on controlled-shift tests and physical consistency.

The full story is in nine slides and the repo: method, equations, numbers and failure cases.

Repo, 7-page report and 16-slide deck:
https://github.com/MAFKING188/Multi-object-motion-estimation

Data: OpenCV vtest.avi (Apache-2.0) and CDNet 2014 highway via BGSLibrary (MIT).

If you work on video or optical flow: what would you improve first, the background model, the flow solver, or the way components are grouped?

#ComputerVision #OpticalFlow #Python #NumPy #SciPy

---

## Pin this as the first comment

```
Two clips, 20 frames each → 19 frame pairs per clip, 38 pairs total.
117 street object rows + 78 highway object rows = 195 rows in metrics.csv.
Runs on CPU only: NumPy, SciPy and Pillow — no GPU, model weights or network.
Code + report + deck: https://github.com/MAFKING188/Multi-object-motion-estimation
```

---

## Hashtags / tags

- **Hashtags (5):** `#ComputerVision` `#OpticalFlow` `#Python` `#NumPy` `#SciPy`
- **People to tag (only if genuine):** tag 2–3 practitioners or classmates working on computer vision / optical flow in the **first comment**, not on the slides. Do not tag the instructor unless they have agreed to be mentioned publicly.
- **Link capitalization check:** GitHub repo name is `MAFKING188/Multi-object-motion-estimation` (matches the live repo).

---

## Alt text per slide

1. **Cover:** Title slide reading “Motion estimation from scratch” with “No OpenCV. No pretrained model. No labels.” beneath it. A street frame shows seven detected components tinted cyan, each with an orange median motion vector; a legend explains the colours and says arrows are drawn ×8.
2. **Problem & output:** A clean grayscale street frame with no annotations. Spec strip states 20 frames per clip, 38 frame pairs, one (u, v) vector per object and 195 rows. An orange band lists No OpenCV, No pretrained model, No labels, with Python, NumPy, SciPy and Pillow named on the right.
3. **Locate:** Three panels show the current frame, the temporal-median background, and the motion mask in cyan. Below, 8 → 7 states that eight walkers produce seven connected components; an inset shows two touching walkers merged into o7 (2,761 px).
4. **Measure:** Dark slide with the brightness-constancy equation Ix u + Iy v + It = 0, the Horn–Schunck energy functional and fixed parameters. A full-width street frame is overlaid with dense flow arrows coloured from white to orange near moving components; background flow is approximately zero and arrows are drawn ×2.
5. **Coarse to fine:** Two side-by-side crops of walker o9 with orange median vectors. Before, single scale gives u = −1.85 px/frame; after, the four-level pyramid gives u = −10.67 px/frame. A resolution ladder runs 768×576 → 384×288 → 192×144 → 96×72.
6. **Results:** Street table lists seven components and their u, v and speed values, with o9 fastest at 11.27 px/frame. Highway frame shows four cyan complete cars and two dashed edge fragments. A bar chart shows the nearest complete car moving 7.1× faster vertically than the far car. Validation strip reports 38 pairs, background motion below 0.1 px/frame and 195 object rows, with a no-ground-truth footnote.
7. **Engineering:** Terminal output for nine passing tests and a one-pair CLI smoke run, using an explicit outputs/test_run folder. Repository file tree, a two-column checklist of the nine tests, and a note distinguishing hand-written Horn–Schunck, pyramid, warping and median code from SciPy helpers.
8. **Limits:** Four observed failure modes: touching silhouettes merge (26 of 117 street components exceed 2,000 px, at least one in 19 of 19 pairs), edge fragments occur in 5 of 19 highway pairs, fixed constants, and no identity over time. A dark panel lists four concrete upgrades; an orange panel explains validation without labels.
9. **Closing:** Three large stacked words — Where. How. How fast. — mapped to median background subtraction, four-level Horn–Schunck flow, and median pooling per component. A comment question asks whether temporal-median background subtraction is still a legitimate baseline in 2026 or whether adaptive and learned background models make it obsolete by default; the GitHub URL is shown in orange.

---

## Posting checklist

- Upload the PDF as a LinkedIn document post (carousel), not as separate images.
- Paste the message above; add the pinned first comment immediately after posting.
- Attach the alt text above to each slide.
- Reply to comments with specific numbers or slides rather than generic “thanks”.
