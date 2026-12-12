# Qwen3-VL 4B · domain preview

CPU · longest edge 320 px · raw router and direct answer only. Responses may end mid-sentence at 90 tokens. No specialist predictions or verified labels.

## food-ingredients

<img width="240" src="domain_images/IMG_3460.jpeg">

Identify and segment the visible ingredients and toppings. Which appear to be bacon, cheese, and mushrooms? Describe how this dish could be made, separating visible evidence from assumptions.

```json
{
  "targets": [
    "bacon",
    "mushrooms",
    "cheese"
  ],
  "ocr": true,
  "depth": false
}
```

```text
Based on the image provided, here is a segmentation and analysis of visible ingredients and toppings, with clear distinctions between what is visible and what is assumed.

—

🔍 **Visible Ingredients and Toppings (Based on Image Evidence):**

1. **Base Dish:**  
   - A thick, creamy, porridge-like or oatmeal-like base (possibly oatmeal, barley, or a grain porridge).  
   - The texture appears moist and slightly
```

## subway-cable-lines

<img width="240" src="domain_images/IMG_3136.jpeg">

Describe the overhead electrical cable and pipeline runs in this subway station. Locate the main bundles and read any visible station or line signage.

```json
{"targets":[],"ocr":true,"depth":false}
```

```text
In this subway station, the overhead electrical cable and pipeline runs are prominently featured in the upper portion of the image, running horizontally across the ceiling and supported by metal brackets. The main bundles consist of thick, black, insulated cables, likely for power and/or signaling, bundled together and secured with yellow and black striped ties. These cables are routed along the ceiling and appear to be part of a larger overhead infrastructure system, possibly feeding power to the trains or
```

## jewelry-display

<img width="240" src="domain_images/IMG_3090.webp">

Identify and segment the rings, necklaces, and earrings. Compare their visible colors, materials, and textures, and read the brand name if visible. Do not infer price without catalog data.

```json
{
  "targets": [
    "ring",
    "necklace",
    "earring"
  ],
  "ocr": true,
  "depth": false
}
```

```text
Based on the visual analysis of the image, here is a segmentation and description of the jewelry items, their visible colors, materials, textures, and brand name:

---

**1. Rings**

- **Location**: Center of the top box, in a small open box.
- **Appearance**: A single ring with a small, round, clear stone (likely a diamond or similar gem) set in a simple, possibly platinum or white gold band.
-
```

## yeonhui-storefront

<img width="240" src="domain_images/IMG_3083.webp">

Read and normalize the cafe name on this storefront, identify the visible address or location clues, and state what external place record would be needed to verify its map and official social links.

```json
{
  "targets": [],
  "ocr": true,
  "depth": false
}
```

```text
Normalized Cafe Name:  
**Kavárna Praha**

Visible Address or Location Clues:  
- The storefront is located on a street with a brick facade and large green-framed windows above the entrance.  
- The sign includes “Café Brunch Pasta” — suggesting it serves breakfast, brunch, and pasta.  
- The name “Kavárna Praha” is in Czech, meaning “Café Prague”
```

## korean-street-food

<img width="240" src="domain_images/IMG_2942.webp">

Identify and segment the Korean street foods visible here, including tteokbokki, sundae, skewers, and fried items where present. Distinguish observations from uncertain dish guesses.

```json
{
  "targets": [
    "tteokbokki",
    "sundae",
    "skewers",
    "fried items"
  ],
  "ocr": true,
  "depth": false
}
```

```text
Based on the visual evidence in the image, here is a segmented identification of the Korean street foods present, with clear observations and noted uncertainties:

✅ **Confirmed: Tteokbokki (Korean Rice Cakes in Spicy Sauce)**
- Located in the green bowl on the left.
- Contains orange-red, glossy, elongated rice cakes (tteok) in a thick, spicy red sauce (typical of tteokb
```

## car-scratch

<img width="240" src="domain_images/IMG_2815.jpeg">

Locate and segment visible scratches or scuffs on the car. Identify the affected body component and describe the apparent damage; identify make only if visible evidence supports it.

```json
{
  "targets": [
    "scratches",
    "scuffs"
  ],
  "ocr": true,
  "depth": false
}
```

```text
Visible Scratches/Scuffs:
- Location: Lower rear quarter panel, just behind the rear wheel arch, and extending slightly along the side of the car near the bumper.
- Affected Body Component: Rear quarter panel and bumper area.
- Description: There are multiple small, shallow scratches and scuffs along the lower edge of the rear quarter panel, near the wheel arch. The damage appears as faint, linear marks with slight discoloration and
```

## traditional-garment

<img width="240" src="domain_images/IMG_2772.jpeg">

Describe and segment the displayed traditional garment and its visible parts. Give a likely cultural origin only with calibrated uncertainty, and suggest a reference source needed to verify it.

```json
{
  "targets": [
    "fringed garment",
    "red shirt",
    "beaded strap",
    "wooden tool",
    "hanging tool"
  ],
  "ocr": true,
  "depth": false
}
```

```text
The displayed garment is a **fringed, beadwork-adorned, full-length tunic or robe**, likely of **North American Indigenous origin**, specifically from the **Plains or Great Plains region** (e.g., Lakota, Cheyenne, or Arapaho). It features:

---

**Segmentation and Description:**

1. **Main Body (Tunic/Robe):**
   - **Material:** Appears to be de
```

## high-contrast-concept-car

<img width="240" src="domain_images/IMG_2757.jpeg">

Describe the concept car and locate its visible design features despite the strong exposure and contrast. Avoid guessing the make or model if the image does not support it.

```json
{"targets":[],"ocr":true,"depth":false}
```

```text
The image displays a concept car presented in a high-contrast, minimalist environment, likely a studio or exhibition setting. The vehicle is positioned centrally on a white platform, with a strong backlighting effect that creates a glowing, almost ethereal halo around its form. The car’s front end is the primary focus, and despite the intense exposure and contrast, several design features are discernible.

Visible design features include:

1. **Aerodynamic Profile**:
```

## grayscale-city

<img width="240" src="domain_images/IMG_2751.jpeg">

Describe the major landmarks and objects in this monochrome city scene and their spatial arrangement. Identify landmarks only when visual evidence is sufficient.

```json
{"targets":[],"ocr":true,"depth":false}
```

```text
In this monochrome city scene, the following major landmarks and objects are identifiable based on visual evidence:

1. **The Column of Victory (National Monument)**:  
   - Located centrally in the background, this is the most prominent landmark.  
   - It is a tall, slender column topped by a statue of a figure (likely the goddess Victoria), standing on a square pedestal.  
   - The column is surrounded by a low, open plaza
```

## soccer-training

<img width="240" src="domain_images/IMG_2744.webp">

Locate the players and ball in this soccer training scene. Describe the visible player-ball interaction and identify the action without inferring events outside this frame.

```json
{
  "targets": [
    "player",
    "ball"
  ],
  "ocr": true,
  "depth": false
}
```

```text
In this soccer training scene, the following players and objects are visible:

- **Players**: Multiple players are scattered across the green field, wearing dark training kits (some with light-colored accents or numbers). One player in a dark kit is actively dribbling the ball. Another player in a dark kit is running toward the ball, seemingly preparing to receive or intercept. A player in a red training top is standing near the sideline, observing. Other players are
```