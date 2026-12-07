# DIP Studio — Algorithms

Every algorithm in the application: what it does, the formula, parameters, where it is used, and where the code is. The same text is shown in the *Properties* panel of the app.

Legend: **Source** = lecture / lab where it was taught; *Module* = standard topic of the module; **★ Extra** = one of the five additional algorithms.

## Contents

* **Adjust** (9): Grayscale, Negative, Log transformation, Gamma (power-law), Contrast stretching, Brightness / Contrast, Intensity-level slicing, Bit-plane slicing, ★ Multi-Scale Retinex
* **Histogram** (5): Histogram equalization, Local histogram equalization, Adaptive equalization (tiles), CLAHE, Histogram matching
* **Noise** (6): Gaussian noise, Uniform noise, Salt & pepper noise, Rayleigh noise, Erlang (gamma) noise, Exponential noise
* **Restoration** (11): Arithmetic mean, Geometric mean, Harmonic mean, Contraharmonic mean, Median filter, Max filter, Min filter, Midpoint filter, Alpha-trimmed mean, Adaptive local noise reduction, Adaptive median filter
* **Spatial Filters** (7): Box (average) filter, Gaussian blur, Laplacian sharpening, Unsharp mask / high-boost, Custom 3×3 kernel, ★ Bilateral filter, ★ Kuwahara filter
* **Frequency Domain** (4): Fourier spectrum, Low-pass filter, High-pass filter, High-frequency emphasis
* **Edge Detection** (6): Roberts cross, Prewitt, Sobel, Laplacian, Marr-Hildreth (LoG), Canny
* **Morphology** (8): Erosion, Dilation, Opening, Closing, Morphological gradient, Top-hat, Black-hat (bottom-hat), Boundary extraction
* **Segmentation** (6): Global threshold, Iterative global threshold, Otsu threshold, Adaptive (local mean) threshold, Region growing, ★ K-means colour segmentation
* **Geometry** (7): Resize, Rotate (any angle), Rotate 90°, Flip horizontal, Flip vertical, Crop, ★ Seam carving (content-aware resize)

## ★ The five additional algorithms — in detail

These five are **not** in the module. They are marked with ★ in the menus, the
algorithm list, the Properties panel and the History. Code: `algorithms/extra.py`.

### ★1 Bilateral filter  (`bilateral_filter`)
* **Idea.** A Gaussian blur averages neighbours by distance only, so it also averages
  *across* edges and blurs them. The bilateral filter multiplies the distance weight by a
  second weight that is small when the neighbour's colour is very different.
* **Formula.** `BF[I]_p = (1/W_p) Σ_q G_σs(‖p − q‖) · G_σr(‖I_p − I_q‖) · I_q`,
  `W_p = Σ_q G_σs · G_σr`, `G_σ(x) = exp(−x² / 2σ²)`.
* **Implementation.** Loop over the offsets (dy, dx) of the window; for each offset take the
  whole shifted image `q`, compute the two weights for all pixels at once, accumulate
  `Σ w·q` and `Σ w`, divide at the end. Colour distance uses R, G, B together.
* **Input / output.** Grey or colour image → image of the same size.
* **Parameters.** *radius* (window size), *σ space* (how far neighbours count),
  *σ range* (how different a colour may be and still count; small = edges kept strongly).
* **Why / where.** Denoising photos without losing edges, skin smoothing, cartoon effects,
  HDR tone mapping. Compare in the app with *Gaussian blur* on the same noisy image.

### ★2 Kuwahara filter  (`kuwahara_filter`)
* **Idea.** Around each pixel take 4 overlapping squares (top-left, top-right, bottom-left,
  bottom-right), each (r+1)×(r+1). Output the **mean of the square with the smallest
  variance**. Near an edge the most uniform square lies completely on one side, so the edge
  is not mixed — flat areas become smooth, edges stay sharp ("oil painting").
* **Formula.** `f̂(x,y) = m_k`, `k = argmin_i σ²_i`, `σ² = E[x²] − (E[x])²`.
* **Implementation.** Means and variances of all squares from **integral images**
  (summed-area tables), so each square costs 4 look-ups whatever its size. The variance is
  computed on brightness; the chosen quadrant's mean is taken for every colour channel.
* **Parameters.** *radius r* — bigger = stronger painting effect.
* **Why / where.** Edge-preserving smoothing, artistic filters, noise in medical images.

### ★3 K-means colour segmentation  (`kmeans_segmentation`)
* **Idea.** Treat every pixel as a point (R, G, B). Find k centres so that every pixel is
  close to its centre; paint each pixel with its centre colour → k regions / k colours.
* **Objective.** minimise `Σ_k Σ_{x ∈ C_k} ‖x − μ_k‖²`.
* **Steps (Lloyd).** 1) k-means++ start: first centre random, next ones chosen far from the
  existing ones; 2) assign each pixel to the nearest centre; 3) move each centre to the mean
  of its pixels; 4) repeat 2–3 until the centres stop moving or *iterations* is reached.
  The centres are learnt on a random sample of 20 000 pixels (speed), then all pixels are
  assigned.
* **Parameters.** *k* (number of regions/colours), *iterations*, *seed* (repeatable start).
* **Why / where.** Segmentation by colour (the module's thresholds use one grey level),
  colour quantization, posterize effect, separating objects of different colours.

### ★4 Seam carving  (`seam_carving`)
* **Idea.** To make an image narrower, remove a *seam*: a connected path of one pixel per
  row, from top to bottom, going through the least important pixels. Repeat n times.
  Importance = energy = gradient magnitude. Objects (high gradient) keep their shape,
  flat background (sky, wall) is removed.
* **Formulas.** Energy `e = |∂I/∂x| + |∂I/∂y|`.
  Dynamic programming: `M(i,j) = e(i,j) + min(M(i−1,j−1), M(i−1,j), M(i−1,j+1))`.
  The smallest value in the last row is the end of the cheapest seam; follow the stored
  choices back up to get the whole seam.
* **Implementation.** Row-by-row DP (each row vectorised), back-tracking, removal with a
  boolean mask; the energy is recomputed after each seam. *Height* works on the transposed
  image. *Show seams* keeps the original columns of each pixel and paints removed seams red.
* **Parameters.** *Reduce by %*, *direction* (width/height), *mode* (resize / show seams).
* **Why / where.** Photoshop's *Content-Aware Scale*; fitting photos to other screens.
  Compare with *Resize* (which squeezes everything).

### ★5 Multi-Scale Retinex  (`multiscale_retinex`)
* **Idea.** An image = reflectance (the objects) × illumination (the light).
  The illumination changes slowly, so a large Gaussian blur estimates it; dividing it out
  (subtracting in log space) leaves the objects with even lighting.
* **Formula.** `r_σ = log I − log(G_σ * I)`; `MSR = (1/N) Σ_σ r_σ` for three scales
  (small σ: local detail, large σ: tone and colour); the result is stretched to [0, 1]
  between two percentiles.
* **Implementation.** Large Gaussian blurs (σ up to 250) are done in the **frequency
  domain** (DFT of a Gaussian is a Gaussian), otherwise a 1500-tap kernel would be needed.
  Colour images: Retinex on brightness Y, then R, G, B are multiplied by the same gain, so
  colours stay natural.
* **Parameters.** *σ1, σ2, σ3* (0 switches a scale off), *clip low/high %* of the stretch.
* **Why / where.** Shadows, backlit photos, night/underwater/medical images. Compare with
  *Histogram equalization* on the same image: equalization uses one mapping for every pixel,
  Retinex corrects the light locally.


## All algorithms by category


### Adjust

#### Grayscale
*Source:* Module · *Code:* `algorithms/intensity.py` → `grayscale()`

Turns a colour image into shades of grey using the eye's sensitivity to R, G, B.

`Y = 0.299 R + 0.587 G + 0.114 B`

*Used for:* First step for most grayscale algorithms.

#### Negative
*Source:* Module · *Code:* `algorithms/intensity.py` → `negative()`

Reverses the intensity levels: black becomes white.

`s = (L - 1) - r`

*Used for:* Seeing white/grey detail inside dark areas (e.g. mammograms).

#### Log transformation
*Source:* Module · *Code:* `algorithms/intensity.py` → `log_transform()`

Expands dark levels and compresses bright levels.

`s = c · log(1 + r)`

*Parameters:* Constant c (default 1.0, 0.1…2.0)

*Used for:* Displaying images with a huge range of values, e.g. a Fourier spectrum.

#### Gamma (power-law)
*Source:* Module · *Code:* `algorithms/intensity.py` → `gamma_transform()`

γ < 1 brightens the dark part of the image, γ > 1 darkens it.

`s = c · r^γ`

*Parameters:* Gamma γ (default 0.5, 0.05…5.0); Constant c (default 1.0, 0.1…2.0)

*Used for:* Gamma correction of monitors, brightening under-exposed photos.

#### Contrast stretching
*Source:* Module · *Code:* `algorithms/intensity.py` → `contrast_stretch()`

Linearly stretches the levels between two percentiles to the full range 0..1.

`s = (r - r_low) / (r_high - r_low), clipped to [0, 1]`

*Parameters:* Low percentile % (default 1.0, 0.0…20.0); High percentile % (default 99.0, 80.0…100.0)

*Used for:* Low-contrast images (bad lighting, wrong exposure).

#### Brightness / Contrast
*Source:* Module · *Code:* `algorithms/intensity.py` → `brightness_contrast()`

Photoshop-style linear adjustment around middle grey.

`s = contrast · (r - 0.5) + 0.5 + brightness`

*Parameters:* Brightness (default 0.0, -0.5…0.5); Contrast (default 1.2, 0.0…3.0)

*Used for:* Quick manual correction.

#### Intensity-level slicing
*Source:* Module · *Code:* `algorithms/intensity.py` → `intensity_slicing()`

Highlights one band of intensities [A, B].

`s = 1 if A <= r <= B, else 0 (or r)`

*Parameters:* From level (default 0.4, 0…1); To level (default 0.7, 0…1); Mode (default binary)

*Used for:* Showing one material, e.g. blood vessels in an angiogram.

#### Bit-plane slicing
*Source:* Module · *Code:* `algorithms/intensity.py` → `bit_plane()`

Shows one bit of every 8-bit pixel value.

`plane_k(x,y) = (f(x,y) >> k) AND 1`

*Parameters:* Bit plane (7 = most significant) (default 7, 0…7)

*Used for:* Seeing how much each bit contributes; compression, watermarking.

#### ★ Multi-Scale Retinex
*Source:* ★ Extra · *Code:* `algorithms/extra.py` → `multiscale_retinex()`

Separates the light falling on the scene from the objects themselves and removes uneven lighting: dark shadows become visible, the colours stay natural.

`R = 1/N Σ_s [ log I − log(G_σs * I) ],  then stretched to [0, 1]`

*Parameters:* Scale σ1 (default 15, 1…100); Scale σ2 (default 80, 0…300); Scale σ3 (default 250, 0…500); Clip low % (default 1.0, 0…10); Clip high % (default 99.0, 90…100)

*Used for:* Photos with shadows or backlight, night images, medical and underwater images.


### Histogram

#### Histogram equalization
*Source:* Lecture 4.1 · *Code:* `algorithms/histogram.py` → `histogram_equalization()`

Spreads the levels so that the histogram becomes (nearly) flat - higher global contrast. Colour images: only brightness Y is equalized.

`T(r_k) = round((L − 1) · Σ_{j≤k} p(r_j)) = round((L−1) · cdf(r_k))`

*Used for:* Dark, washed-out or low-contrast images.

#### Local histogram equalization
*Source:* Lecture 4.1 · *Code:* `algorithms/histogram.py` → `local_histogram_equalization()`

Every pixel is equalized with the histogram of ITS OWN neighbourhood.

`s(x,y) = (L − 1) · cdf_Sxy( f(x,y) )`

*Parameters:* Window size (default 15, 3…51)

*Used for:* Small details hidden in dark/bright areas that global equalization cannot reach.

#### Adaptive equalization (tiles)
*Source:* Lecture 4.1 · *Code:* `algorithms/histogram.py` → `adaptive_equalization()`

The image is cut into tiles and each tile is equalized on its own. No clipping, no blending: noise is stretched and the tile borders show.

`one T_tile(r) per tile`

*Parameters:* Tile grid (n × n) (default 8, 2…16)

*Used for:* Shown for comparison with CLAHE.

#### CLAHE
*Source:* Lecture 4.1 · *Code:* `algorithms/histogram.py` → `clahe()`

Contrast Limited Adaptive Histogram Equalization: 1) tiles, 2) clip each tile's histogram at a limit and share out the excess, 3) blend the 4 neighbouring tile mappings (bilinear interpolation) so no seams appear. Written by hand (not cv2.createCLAHE).

`limit = clip · N_tile / L;  new = Σ w_i · T_i(r)  (bilinear weights)`

*Parameters:* Clip limit (default 2.0, 0.5…10.0); Tile grid (n × n) (default 8, 2…16)

*Used for:* Local detail: X-rays, retina images, fog.

#### Histogram matching
*Source:* Lecture 4.2 · *Code:* `algorithms/histogram.py` → `histogram_matching()`

Gives the image the histogram (the 'look') of a reference image. Colour + colour reference: R, G, B are matched separately (autumn → green).

`1) s = T1(r) (equalize input)  2) T2 = equalize reference  3) r → z where T2(z) is closest to s (ties: smallest z)`

*Parameters:* Reference image (another image)

*Used for:* Making photos look alike, colour transfer, normalising medical images.


### Noise

#### Gaussian noise
*Source:* Lab Week 7 · *Code:* `algorithms/noise.py` → `gaussian_noise()`

Adds noise whose values follow the normal (bell) curve.

`p(z) = 1/(√(2π)σ) · e^(−(z−z̄)²/2σ²)`

*Parameters:* Mean (default 0.0, -0.5…0.5); Variance (default 0.01, 0.0005…0.2); Random seed (-1 = new every time) (default 1, -1…999)

*Used for:* Sensor noise from poor lighting / high temperature.

#### Uniform noise
*Source:* Lab Week 7 · *Code:* `algorithms/noise.py` → `uniform_noise()`

Every noise value between a and b is equally likely.

`p(z) = 1/(b − a) for a ≤ z ≤ b`

*Parameters:* a (default -0.2, -0.5…0.5); b (default 0.2, -0.5…0.5); Random seed (-1 = new every time) (default 1, -1…999)

*Used for:* Model for quantization noise; random number generation.

#### Salt & pepper noise
*Source:* Lab Week 7 · *Code:* `algorithms/noise.py` → `salt_pepper_noise()`

Random pixels become white (salt) or black (pepper).

`P(z = 1) = P_s,  P(z = 0) = P_p`

*Parameters:* Salt probability (default 0.05, 0…0.5); Pepper probability (default 0.05, 0…0.5); Random seed (-1 = new every time) (default 1, -1…999)

*Used for:* Faulty switching, bit errors in transmission.

#### Rayleigh noise
*Source:* Lab Week 7 · *Code:* `algorithms/noise.py` → `rayleigh_noise()`

Always positive, skewed to the right - the image gets brighter.

`p(z) = 2/b (z−a) e^(−(z−a)²/b) for z ≥ a`

*Parameters:* Scale (default 0.1, 0.01…0.4); Random seed (-1 = new every time) (default 1, -1…999)

*Used for:* Range imaging.

#### Erlang (gamma) noise
*Source:* Lab Week 7 · *Code:* `algorithms/noise.py` → `erlang_noise()`

Positive, skewed noise; the sum of b exponential variables.

`p(z) = a^b z^(b−1) e^(−az) / (b − 1)!`

*Parameters:* Shape b (default 2, 1…10); Scale (1/a) (default 0.05, 0.005…0.3); Random seed (-1 = new every time) (default 1, -1…999)

*Used for:* Laser imaging.

#### Exponential noise
*Source:* Lab Week 7 · *Code:* `algorithms/noise.py` → `exponential_noise()`

Erlang noise with b = 1.

`p(z) = a e^(−az) for z ≥ 0`

*Parameters:* Scale (mean) (default 0.1, 0.01…0.4); Random seed (-1 = new every time) (default 1, -1…999)

*Used for:* Laser imaging.


### Restoration

#### Arithmetic mean
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `arithmetic_mean()`

Average of the window. Reduces Gaussian/uniform noise, blurs edges.

`f̂(x,y) = 1/mn · Σ_{(s,t)∈Sxy} g(s,t)`

*Parameters:* Window m × n (default 3, 3…15)

*Used for:* Gaussian, uniform noise.

#### Geometric mean
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `geometric_mean()`

mn-th root of the product. Smooths like the mean but keeps more detail; one 0 (pepper) makes the whole product 0.

`f̂(x,y) = [ Π g(s,t) ]^(1/mn)`

*Parameters:* Window m × n (default 3, 3…15)

*Used for:* Gaussian noise.

#### Harmonic mean
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `harmonic_mean()`

Removes salt (1/1 adds little), fails on pepper (1/0 is huge).

`f̂(x,y) = mn / Σ 1/g(s,t)`

*Parameters:* Window m × n (default 3, 3…15)

*Used for:* Salt noise, Gaussian noise.

#### Contraharmonic mean
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `contraharmonic_mean()`

Q > 0 removes pepper, Q < 0 removes salt. Q = 0 → arithmetic, Q = −1 → harmonic.

`f̂(x,y) = Σ g^(Q+1) / Σ g^Q`

*Parameters:* Window m × n (default 3, 3…15); Order Q (default 1.5, -5…5)

*Used for:* Salt OR pepper noise (not both).

#### Median filter
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `median_filter()`

Middle value of the sorted window. A single extreme value cannot move the median.

`f̂(x,y) = median{ g(s,t) }`

*Parameters:* Window m × n (default 3, 3…15)

*Used for:* Salt-and-pepper noise; keeps edges.

#### Max filter
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `max_filter()`

Brightest value of the window. Removes pepper, thickens bright lines.

`f̂(x,y) = max{ g(s,t) }`

*Parameters:* Window m × n (default 3, 3…15)

*Used for:* Pepper noise.

#### Min filter
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `min_filter()`

Darkest value of the window. Removes salt, thickens dark lines.

`f̂(x,y) = min{ g(s,t) }`

*Parameters:* Window m × n (default 3, 3…15)

*Used for:* Salt noise.

#### Midpoint filter
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `midpoint_filter()`

Halfway between the minimum and maximum of the window.

`f̂(x,y) = ½ [max + min]`

*Parameters:* Window m × n (default 3, 3…15)

*Used for:* Gaussian and uniform noise.

#### Alpha-trimmed mean
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `alpha_trimmed_mean()`

Sort the window, drop d/2 lowest and d/2 highest values, average the rest.

`f̂(x,y) = 1/(mn − d) · Σ g_r(s,t)`

*Parameters:* Window m × n (default 3, 3…15); d (values trimmed, even) (default 2, 0…48)

*Used for:* Mixed noise: Gaussian + salt-and-pepper.

#### Adaptive local noise reduction
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `adaptive_local_noise()`

Smooths flat areas strongly and leaves edges almost untouched, depending on the local variance.

`f̂ = g − (σ²η / σ²L) · (g − m_L),  ratio ≤ 1`

*Parameters:* Window m × n (default 7, 3…21); Noise variance σ²η (0 = estimate) (default 0.0, 0.0…0.1)

*Used for:* Gaussian noise when edges must stay sharp.

#### Adaptive median filter
*Source:* Lab Week 7 · *Code:* `algorithms/restoration.py` → `adaptive_median()`

Stage A: grow the window until the median is not an impulse. Stage B: keep the pixel if it is not an impulse, else output the median.

`A: z_min < z_med < z_max ?   B: z_min < z_xy < z_max ?`

*Parameters:* Maximum window S_max (default 7, 3…15)

*Used for:* Dense salt-and-pepper noise, with less blurring than a large median.


### Spatial Filters

#### Box (average) filter
*Source:* Module · *Code:* `algorithms/spatial.py` → `box_filter()`

Convolution with a kernel of equal weights.

`w = 1/(mn) · ones(m, n);  g = w ⋆ f`

*Parameters:* Kernel size (default 5, 3…31)

*Used for:* Simple smoothing, removing small details.

#### Gaussian blur
*Source:* Module · *Code:* `algorithms/spatial.py` → `gaussian_filter()`

Convolution with a Gaussian kernel (radius 3σ), done as two 1-D passes.

`w(s,t) = K · e^(−(s²+t²)/2σ²)`

*Parameters:* Sigma σ (default 2.0, 0.3…15.0)

*Used for:* Smoothing without box artefacts; first step of Canny, LoG, unsharp mask.

#### Laplacian sharpening
*Source:* Module · *Code:* `algorithms/spatial.py` → `laplacian_sharpen()`

Adds the second derivative (which is large at edges) to sharpen.

`∇²f = f(x+1,y) + f(x−1,y) + f(x,y+1) + f(x,y−1) − 4f(x,y);   g = f − c∇²f`

*Parameters:* Kernel (default 4-neighbour); Strength c (default 1.0, 0.1…3.0)

*Used for:* Bringing out fine detail.

#### Unsharp mask / high-boost
*Source:* Module · *Code:* `algorithms/spatial.py` → `unsharp_mask()`

Subtract a blurred copy to get the 'mask' of details, then add it back k times.

`mask = f − f_blur;   g = f + k · mask   (k > 1: high-boost)`

*Parameters:* Blur σ (default 2.0, 0.3…10); Amount k (default 1.0, 0.1…5.0)

*Used for:* Printing and publishing; the 'Unsharp Mask' filter of Photoshop.

#### Custom 3×3 kernel
*Source:* Module · *Code:* `algorithms/spatial.py` → `custom_kernel()`

Type any 3 × 3 kernel and convolve with it (default = sharpen).

`g(x,y) = Σ_s Σ_t w(s,t) f(x−s, y−t)`

*Parameters:* w(−1,−1) (default 0, -10…10); w(−1,0) (default -1, -10…10); w(−1,1) (default 0, -10…10); w(0,−1) (default -1, -10…10); w(0,0) (default 5, -10…20); w(0,1) (default -1, -10…10); w(1,−1) (default 0, -10…10); w(1,0) (default -1, -10…10); w(1,1) (default 0, -10…10); Divide by sum of weights (default False)

*Used for:* Experimenting with convolution.

#### ★ Bilateral filter
*Source:* ★ Extra · *Code:* `algorithms/extra.py` → `bilateral_filter()`

Smooths noise but keeps edges sharp: each neighbour's weight depends on its distance AND on how similar its colour is. Across an edge the colours differ a lot, so the weight is almost 0 and the edge is not blurred.

`BF[I]_p = 1/W_p · Σ_q G_σs(‖p−q‖) · G_σr(|I_p − I_q|) · I_q`

*Parameters:* Radius (default 4, 1…10); σ space (pixels) (default 3.0, 0.5…10); σ range (intensity) (default 0.1, 0.01…0.5)

*Used for:* Skin smoothing, denoising photos, cartoon effects, HDR tone mapping.

#### ★ Kuwahara filter
*Source:* ★ Extra · *Code:* `algorithms/extra.py` → `kuwahara_filter()`

Looks at 4 overlapping square regions around the pixel and takes the mean of the region with the smallest variance (the most uniform). Edges are kept, flat areas are smoothed - the image looks like an oil painting.

`f̂(x,y) = m_k,  k = argmin_{i∈{1..4}} σ²_i`

*Parameters:* Radius r (default 4, 1…12)

*Used for:* Artistic 'oil paint' effect, noise removal in medical images while keeping edges.


### Frequency Domain

#### Fourier spectrum
*Source:* Module · *Code:* `algorithms/frequency.py` → `spectrum()`

Shows the centred magnitude of the 2-D DFT, with a log scale.

`F(u,v) = Σ Σ f(x,y) e^(−j2π(ux/M + vy/N)),   show log(1 + |F|)`

*Used for:* Seeing periodic noise, orientation of structures.

#### Low-pass filter
*Source:* Module · *Code:* `algorithms/frequency.py` → `lowpass_filter()`

Keeps the low frequencies (slow changes) → smoothing. The ideal filter causes ringing.

`Ideal: H = 1 if D ≤ D0;  Butterworth: 1/(1+(D/D0)^2n);  Gaussian: e^(−D²/2D0²)`

*Parameters:* Type (default gaussian); Cut-off D0 (default 40, 2…300); Butterworth order n (default 2, 1…10)

*Used for:* Smoothing, removing fine noise.

#### High-pass filter
*Source:* Module · *Code:* `algorithms/frequency.py` → `highpass_filter()`

Keeps the high frequencies (edges, detail). Result shown around grey 0.5.

`H_HP(u,v) = 1 − H_LP(u,v)`

*Parameters:* Type (default gaussian); Cut-off D0 (default 20, 2…300); Butterworth order n (default 2, 1…10)

*Used for:* Edge enhancement.

#### High-frequency emphasis
*Source:* Module · *Code:* `algorithms/frequency.py` → `high_frequency_emphasis()`

Sharpens in the frequency domain while keeping the low frequencies (tone).

`H_hfe = k1 + k2 · H_HP`

*Parameters:* Cut-off D0 (default 30, 2…300); Offset k1 (default 0.5, 0…2); Boost k2 (default 1.5, 0…5)

*Used for:* Sharpening X-ray images.


### Edge Detection

#### Roberts cross
*Source:* Module · *Code:* `algorithms/edges.py` → `roberts()`

2 × 2 diagonal differences; small and fast, sensitive to noise.

`gx = z9 − z5,  gy = z8 − z6,  M = √(gx² + gy²)`

*Parameters:* Threshold (0 = no) (default 0.0, 0…1)

*Used for:* Fast simple edges.

#### Prewitt
*Source:* Module · *Code:* `algorithms/edges.py` → `prewitt()`

3 × 3 first-derivative masks with equal weights.

`gx = (z7+z8+z9) − (z1+z2+z3)`

*Parameters:* Threshold (0 = no) (default 0.0, 0…1)

*Used for:* Edge maps.

#### Sobel
*Source:* Module · *Code:* `algorithms/edges.py` → `sobel()`

3 × 3 first-derivative masks with weight 2 in the middle (also smooths a little).

`gx = (z7+2z8+z9) − (z1+2z2+z3)`

*Parameters:* Threshold (0 = no) (default 0.0, 0…1); Output (default magnitude)

*Used for:* The most common gradient operator.

#### Laplacian
*Source:* Module · *Code:* `algorithms/edges.py` → `laplacian_edges()`

Second derivative; gives double edges and is very sensitive to noise.

`|∇²f|`

*Parameters:* Kernel (default 8-neighbour)

*Used for:* Finding fine detail, zero crossings.

#### Marr-Hildreth (LoG)
*Source:* Module · *Code:* `algorithms/edges.py` → `marr_hildreth()`

Blur with a Gaussian, take the Laplacian, mark the zero crossings.

`edges = zero crossings of ∇²(G_σ * f)`

*Parameters:* Gaussian σ (default 2.0, 0.5…8); Zero-crossing threshold (default 0.04, 0…0.5)

*Used for:* Closed, thin edge contours.

#### Canny
*Source:* Module · *Code:* `algorithms/edges.py` → `canny()`

1) Gaussian blur 2) Sobel gradient 3) non-maximum suppression 4) double threshold 5) hysteresis (keep weak edges connected to strong ones).

`strong: M ≥ T_H,  weak: T_L ≤ M < T_H`

*Parameters:* Gaussian σ (default 1.4, 0.5…5); Low threshold (default 0.05, 0.0…1); High threshold (default 0.15, 0.0…1)

*Used for:* Best general-purpose edge detector.


### Morphology

#### Erosion
*Source:* Module · *Code:* `algorithms/morphology.py` → `erosion()`

Shrinks white objects: a pixel stays white only if the SE fits inside the object.

`A ⊖ B = { z | (B)_z ⊆ A };  gray: min over B`

*Parameters:* Structuring element (default square); Size (default 3, 3…31); Binarize first (default True); Binarize threshold (default 0.5, 0…1)

*Used for:* Removing small white noise.

#### Dilation
*Source:* Module · *Code:* `algorithms/morphology.py` → `dilation()`

Grows white objects: a pixel becomes white if the SE touches the object.

`A ⊕ B = { z | (B̂)_z ∩ A ≠ ∅ };  gray: max over B`

*Parameters:* Structuring element (default square); Size (default 3, 3…31); Binarize first (default True); Binarize threshold (default 0.5, 0…1)

*Used for:* Bridging gaps, filling holes.

#### Opening
*Source:* Module · *Code:* `algorithms/morphology.py` → `opening()`

Erosion, then dilation. Removes small objects and thin bridges.

`A ∘ B = (A ⊖ B) ⊕ B`

*Parameters:* Structuring element (default square); Size (default 5, 3…31); Binarize first (default True); Binarize threshold (default 0.5, 0…1)

*Used for:* Cleaning noise around objects.

#### Closing
*Source:* Module · *Code:* `algorithms/morphology.py` → `closing()`

Dilation, then erosion. Fills small holes and narrow gaps.

`A • B = (A ⊕ B) ⊖ B`

*Parameters:* Structuring element (default square); Size (default 5, 3…31); Binarize first (default True); Binarize threshold (default 0.5, 0…1)

*Used for:* Joining broken parts, filling holes.

#### Morphological gradient
*Source:* Module · *Code:* `algorithms/morphology.py` → `morph_gradient()`

Dilation minus erosion: highlights the outlines of regions.

`g = (f ⊕ b) − (f ⊖ b)`

*Parameters:* Structuring element (default square); Size (default 3, 3…15); Binarize first (default False); Binarize threshold (default 0.5, 0…1)

*Used for:* Edge detection.

#### Top-hat
*Source:* Module · *Code:* `algorithms/morphology.py` → `top_hat()`

Image minus its opening: keeps small bright objects, removes uneven background.

`T_hat = f − (f ∘ b)`

*Parameters:* Structuring element (default disk); Size (default 15, 3…61); Binarize first (default False); Binarize threshold (default 0.5, 0…1)

*Used for:* Correcting non-uniform lighting before thresholding.

#### Black-hat (bottom-hat)
*Source:* Module · *Code:* `algorithms/morphology.py` → `black_hat()`

Closing minus the image: keeps small dark objects.

`B_hat = (f • b) − f`

*Parameters:* Structuring element (default disk); Size (default 15, 3…61); Binarize first (default False); Binarize threshold (default 0.5, 0…1)

*Used for:* Finding dark details on a bright background.

#### Boundary extraction
*Source:* Module · *Code:* `algorithms/morphology.py` → `boundary_extraction()`

Binary object minus its erosion: the outline of every object.

`β(A) = A − (A ⊖ B)`

*Parameters:* Structuring element (default square); Size (default 3, 3…15); Binarize threshold (default 0.5, 0…1)

*Used for:* Contours of objects.


### Segmentation

#### Global threshold
*Source:* Module · *Code:* `algorithms/segmentation.py` → `global_threshold()`

Pixels brighter than T become white (object), others black.

`g(x,y) = 1 if f(x,y) > T, else 0`

*Parameters:* Threshold T (default 0.5, 0…1); Invert (default False)

*Used for:* Simple object/background separation.

#### Iterative global threshold
*Source:* Module · *Code:* `algorithms/segmentation.py` → `iterative_threshold()`

Starts from the mean; repeatedly sets T to the average of the two class means.

`T = (m1 + m2) / 2, repeat until |ΔT| < Δ`

*Parameters:* Stop when ΔT < (default 0.001, 0.0001…0.05); Invert (default False)

*Used for:* Automatic threshold for bimodal histograms.

#### Otsu threshold
*Source:* Module · *Code:* `algorithms/segmentation.py` → `otsu_threshold()`

Chooses the threshold that maximises the between-class variance.

`σ²_B(k) = (m_G P1(k) − m(k))² / (P1(k)(1 − P1(k)))`

*Parameters:* Invert (default False)

*Used for:* Automatic optimal threshold.

#### Adaptive (local mean) threshold
*Source:* Module · *Code:* `algorithms/segmentation.py` → `adaptive_threshold()`

Every pixel has its own threshold: the mean of its neighbourhood minus C.

`T(x,y) = m_Sxy − C`

*Parameters:* Window size (default 31, 3…151); Offset C (default 0.03, -0.2…0.2); Invert (default False)

*Used for:* Uneven lighting, e.g. photographed documents.

#### Region growing
*Source:* Module · *Code:* `algorithms/segmentation.py` → `region_growing()`

Grows a region from a seed pixel, adding connected pixels of similar intensity.

`add q if q is 8-connected to the region and |f(q) − f(seed)| ≤ tol`

*Parameters:* Seed X (% of width) (default 50, 0…100); Seed Y (% of height) (default 50, 0…100); Tolerance (default 0.1, 0.01…0.5)

*Used for:* Segmenting one object, e.g. a tumour or a lake.

#### ★ K-means colour segmentation
*Source:* ★ Extra · *Code:* `algorithms/extra.py` → `kmeans_segmentation()`

Groups all pixels into k clusters of similar colour and paints each pixel with the mean colour of its cluster (k-means++ start, then Lloyd's iterations).

`minimise Σ_k Σ_{x∈C_k} ‖x − μ_k‖²:  assign to nearest μ, recompute μ`

*Parameters:* Number of clusters k (default 4, 2…16); Iterations (default 15, 1…50); Random seed (default 1, 0…999)

*Used for:* Colour segmentation, colour quantization (fewer colours), posterize effect.


### Geometry

#### Resize
*Source:* Module · *Code:* `algorithms/geometry.py` → `resize()`

Changes the size with inverse mapping and interpolation.

`bilinear: v = (1−a)(1−b)f00 + a(1−b)f10 + (1−a)b f01 + ab f11`

*Parameters:* Scale % (default 50, 5…400); Interpolation (default bilinear)

*Used for:* Zooming and shrinking.

#### Rotate (any angle)
*Source:* Module · *Code:* `algorithms/geometry.py` → `rotate()`

Rotates about the centre using inverse mapping.

`[x, y] = R(−θ) [x' − c, y' − c] + c`

*Parameters:* Angle (degrees) (default 15, -180…180); Interpolation (default bilinear)

*Used for:* Straightening photos.

#### Rotate 90°
*Source:* Module · *Code:* `algorithms/geometry.py` → `rotate_90()`

Rotates by 90 degrees.

*Parameters:* Direction (default clockwise)

#### Flip horizontal
*Source:* Module · *Code:* `algorithms/geometry.py` → `flip_horizontal()`

Mirror left ↔ right.

#### Flip vertical
*Source:* Module · *Code:* `algorithms/geometry.py` → `flip_vertical()`

Mirror top ↔ bottom.

#### Crop
*Source:* Module · *Code:* `algorithms/geometry.py` → `crop()`

Cuts the given percentage from each side.

*Parameters:* Left % (default 10, 0…45); Top % (default 10, 0…45); Right % (default 10, 0…45); Bottom % (default 10, 0…45)

#### ★ Seam carving (content-aware resize)
*Source:* ★ Extra · *Code:* `algorithms/extra.py` → `seam_carving()`

Makes the image narrower (or lower) by removing, one at a time, the connected path of pixels with the lowest energy. Unimportant flat areas disappear, important objects keep their shape. 'Show seams' paints the removed paths red.

`e = |∂I/∂x| + |∂I/∂y|;  M(i,j) = e(i,j) + min(M(i−1,j−1), M(i−1,j), M(i−1,j+1))`

*Parameters:* Reduce by % (default 20, 1…50); Direction (default width); Mode (default resize)

*Used for:* Content-Aware Scale in Photoshop, fitting photos to other aspect ratios.
