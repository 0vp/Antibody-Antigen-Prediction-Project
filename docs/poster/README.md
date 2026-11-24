# Poster source

One artboard, print-fixed at 36 × 48 inches portrait (3456 × 4608 px at 96 px/inch),
exporting to a single PDF page at true size.

| File | What it is |
| --- | --- |
| `Main.dc.html` | the poster itself — a self-contained page, no build step |
| `canvas.json` | frame size and print mode |

## Editing it

Open `Main.dc.html` in a browser to see it at full size. It is plain HTML with inline
styles; there is nothing to compile.

Two things to be careful of when changing it:

**The architecture figure is absolutely positioned.** Every box carries explicit
`left`/`top`/`width`/`height`, and the arrows between them are separate SVGs whose
coordinates are derived from those box edges. Moving a box means recomputing every arrow
that touches it — an arrow leaves the middle of one box's edge and stops 1 px short of
the next. This layout is deliberate: it keeps each box individually selectable and
retypable rather than welded into one image.

**Fonts are loaded from the network with local fallbacks.** The boxes in the figure are
fixed height, so a substitute font with wider glyphs would push text past their edges and
into a neighbour. The fallback stacks (`Source Serif 4 → Source Serif Pro → Georgia`,
`Inter → Helvetica Neue → Arial`) were chosen for close metrics, and the boxes carry
vertical slack on top of that. If you raise a font size inside the figure, raise the box
height too.

## Colour

Blue `#2a78d6` is the baseline, orange `#eb6834` is our addition; everything else is
near-black on white. The pair was checked for colour-vision deficiency separation
(ΔE 24.7 protan, 32.7 tritan) so the two methods stay distinguishable in the table and
the figure, and both clear 3:1 contrast against the page.
