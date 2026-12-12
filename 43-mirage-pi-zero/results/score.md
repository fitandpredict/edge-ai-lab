# Mirage on the Pi Zero 2 W: ep 34's 20-photo test, scored by hand (11 Dec 2026)

Same photos and the same R/H/W rules as `34-pi-zero-sees/code/photos/test/score.md`. Mirage's answer = its
top object names plus the first part of its `reasoning` line. Pi: cactus-compute 4.3.1, engine 4.2.2, mirage.cact
sha 4249a0f7…, CACTUS_TELEMETRY=0, offline. Overlays: `results/overlays/`.

| # | Truth | Mirage says | Score | s on Pi |
|---|---|---|---|---|
| 01 | pen | pencil 0.86 | H | 3.3 |
| 02 | stapler | "white cylindrical tube with silver cap" | W | 4.8 |
| 03 | smart watch | pen + logo; the 0652 on the screen is boxed as "logo", not read | W | 5.1 |
| 04 | glasses | eyeglasses 0.80, hinge | R | 6.1 |
| 05 | Minion toy | "two gray toy soldiers with blue helmets… holding a gun" | W | 6.0 |
| 06 | computer mouse | computer mouse 0.74, scroll wheel, USB cable | R | 6.0 |
| 07 | microcontroller | "electronic device" 0.88 | H | 4.1 |
| 08 | remote | "handheld console" with keypad | W | 6.4 |
| 09 | calculator | calculator 0.92, keypad, display | R | 8.0 |
| 10 | pen, calculator | calculator, pen, (+ ruler) | R | 10.0 |
| 11 | smart phone | remote control 0.89 | W | 5.5 |
| 12 | multimeter | guitar picks 0.92 + display | W | 8.6 |
| 13 | USB hub | hair dryer | W | 6.0 |
| 14 | earphones | "coiled cable with connectors" | H | 5.4 |
| 15 | glasses, Minion | "two electrical switches with wires" | W | 5.7 |
| 16 | pen, stapler, calculator | calculator ×2, pen; misses the stapler | H | 7.1 |
| 17 | microcontroller, multimeter | digital multimeter 0.85; misses the board | H | 7.2 |
| 18 | AA battery | "silver cylindrical metal object with black cap" (vague, but not a lighter) | H | 5.2 |
| 19 | ink bottle | bottle with label | R | 6.9 |
| 20 | box of staples | "white card with pink hearts"; OCR reads **"Staples"** and "DOLLAR" | W | 4.6 |

## Totals

| | Right | Half | Wrong | Time per photo on the Pi | Peak RAM |
|---|---|---|---|---|---|
| SmolVLM 256M, one sentence (ep 34) | 9 | 6 | 5 | ~111 s (photo 1) | 280 MB |
| SmolVLM 500M, one sentence (ep 34) | 13 | 6 | 1 | ~12 min (photo 2) | 276 MB + SD-card paging |
| **Mirage (22 MB)** | **5** | **6** | **9** | **3.3–10.0 s (median ~6 s)** | **177 MB** |

## What stands out

- **It knows *where*, not *what*.** Boxes and masks hug the objects even when the name is wrong (the stapler's
  outline, the Minion's outline as "toy soldier", the USB hub as "hair dryer" with a clean mask).
- **OCR is weak on real photos:** keypad digits come out (0–9, DEL, AC, Ans), the staples box gives "Staples",
  but brand text is garbage ("nilenf", "BANID") and the watch time 06:52 is not read (SmolVLM 256M did read it).
- **Speed scales with how much it finds:** 3.3 s for one pencil, 10 s for a calculator with 30 text boxes, 12 s
  for a cluttered kitchen (scan_026), where the reasoning line ran away ("blue towel, blue towel…").
- **Heat:** 48 °C → 77 °C over the 31-photo batch (195 s), no heatsink. Throttle point 80 °C.

## ChipDex photos (vs what Gemini / Gemma said in ep 40; no ground truth, so "agrees" not "right")

Mirage agrees with the cloud on scan_025 (smartphone) only. 018/019 laptop → "refrigerator"; 020/022 smartwatch
→ "smartphone, car" / "laptop"; 023 multimeter → "cable tie"; 005/006 monitor → "geometric metal structure"
(those two were the rotated `_upright` copies with black corners, an unfair input); 026 phone → kitchen scene,
runaway reasoning. ChipDex's photos are dim, angled and close: the hardest set.
