# LinkedIn post copy — Multi-Object Motion Estimation

**Document to upload:** `linkedin_carousel_9slides.pdf` (9 slides, 4:5, 1080×1350)

---

## Ready-to-post message

20 frames per clip. 38 frame pairs. 195 object rows. Background motion below 0.1 px/frame.

No OpenCV. No pretrained model. No labels. Just temporal-median background subtraction, a hand-written 4-level Horn–Schunck solver, and a median flow vector pooled inside each connected component.

I tested it on two real clips: eight pedestrians in a street scene, and four complete cars plus one entering car on a highway. The street clip shows both what works and what breaks: the fastest walker reaches 11.27 px/frame, while two touching walkers merge into one 2,761 px component and share a single vector.

Nine slides cover the method, the measured numbers, and the limits — including why I do not call these ground-truth measurements.

Data: OpenCV `vtest.avi` (Apache-2.0) and CDNet 2014 `highway` via BGSLibrary (MIT).

Code, 7-page report and 16-slide deck:
https://github.com/MAFKING188/Multi-object-motion-estimation

Is median background subtraction still a fair baseline in 2026 — or should GMM/MOG2 replace it by default?

#ComputerVision #OpticalFlow #ComputerVisionResearch #Python #NumPy #SciPy #OpenSource

---

## Tags / people to tag

- **Hashtags (in the post above):** `#ComputerVision` `#OpticalFlow` `#ComputerVisionResearch` `#Python` `#NumPy` `#SciPy` `#OpenSource`
- **People to tag (only if genuine):** tag 2–3 practitioners or classmates working on computer vision / optical flow in the **first comment**, not on the slides. Do not tag the instructor unless they have agreed to be mentioned publicly.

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
9. **Closing:** Three large stacked words — Where. How. How fast. — mapped to median background subtraction, four-level Horn–Schunck flow, and median pooling per component. A comment question asks whether median background subtraction should be replaced by GMM/MOG2; the GitHub URL is shown in orange.

---

## Posting checklist

- Upload the PDF as a LinkedIn document post (carousel), not as separate images.
- Paste the message above; put the GitHub link in the first comment too if LinkedIn truncates the post.
- Attach the alt text above to each slide.
- Reply to comments with specific numbers or slides rather than generic “thanks”.
