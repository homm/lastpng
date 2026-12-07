use super::{BitDepth, ColorType, RowImage};

pub(super) struct Candidate {
    pub pixels: Vec<u8>,
    pub color: ColorType,
    pub colors: Vec<u8>,
    pub alpha: Vec<u8>,
}

pub(super) fn candidates(
    image: &RowImage<'_>,
    mut visit: impl FnMut(Candidate) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let width = image.width as usize;
    if image.color == ColorType::Grayscale {
        let mut used = [false; 256];
        for &value in image.rows.iter().copied().flatten() {
            used[value as usize] = true;
        }
        let mut lut = [0u8; 256];
        let mut colors = Vec::new();
        for (value, &present) in used.iter().enumerate() {
            if present {
                lut[value] = (colors.len() / 3) as u8;
                colors.extend_from_slice(&[value as u8; 3]);
            }
        }
        if colors.len() != 768 {
            visit(Candidate {
                pixels: remap_rows(image.rows, &lut),
                color: ColorType::Indexed,
                colors,
                alpha: Vec::new(),
            })?;
        }
        return Ok(());
    }
    let palette = image.palette.unwrap();
    let count = palette.len() / 3;
    if count < 3 {
        return Ok(());
    }
    let mut horizontal = vec![0u64; count * count];
    let mut vertical = vec![0u64; count * count];
    let mut edge = vec![0usize; count];
    for (y, row) in image.rows.iter().enumerate() {
        edge[row[0] as usize] += 1;
        edge[row[width - 1] as usize] += 1;
        for (x, &value) in row.iter().enumerate() {
            let a = value as usize;
            if x > 0 {
                let b = row[x - 1] as usize;
                if a != b {
                    horizontal[a * count + b] += 1;
                    horizontal[b * count + a] += 1;
                }
            }
            if y > 0 {
                let b = image.rows[y - 1][x] as usize;
                if a != b {
                    vertical[a * count + b] += 1;
                    vertical[b * count + a] += 1;
                }
            }
        }
    }
    let first = (0..count)
        .max_by_key(|&i| (edge[i], std::cmp::Reverse(i)))
        .unwrap();
    let alpha = image.transparency.unwrap_or_default();
    let mut previous = Vec::new();
    for rgb_weighted in [true, false] {
        let mut weights = vec![0u64; count * count];
        for a in 0..count {
            for b in 0..a {
                let weight = horizontal[a * count + b] * if rgb_weighted { 1 } else { 10 }
                    + vertical[a * count + b];
                if weight == 0 {
                    continue;
                }
                let weight = if rgb_weighted {
                    let mut distance = (0..3)
                        .map(|c| {
                            (f64::from(palette[a * 3 + c]) - f64::from(palette[b * 3 + c])).powi(2)
                        })
                        .sum::<f64>();
                    distance += (f64::from(alpha.get(a).copied().unwrap_or(255))
                        - f64::from(alpha.get(b).copied().unwrap_or(255)))
                    .powi(2);
                    (weight as f64 * (1.0 + 3.0 * (-distance / 250.0).exp()) * 1024.0).round()
                        as u64
                } else {
                    weight
                };
                weights[a * count + b] = weight;
                weights[b * count + a] = weight;
            }
        }
        let mut order = ezeng_order(&weights, count);
        improve_order(&mut order, &weights);
        let mut at = order.iter().position(|&i| i == first).unwrap();
        if at >= count / 2 {
            order.reverse();
            at = count - 1 - at;
        }
        order.rotate_left(at);
        if order.iter().copied().eq(0..count) || order == previous {
            continue;
        }
        previous = order.clone();
        let mut lut = [0u8; 256];
        let mut colors = Vec::with_capacity(palette.len());
        let mut transparency = Vec::with_capacity(count);
        for (new, &old) in order.iter().enumerate() {
            lut[old] = new as u8;
            colors.extend_from_slice(&palette[old * 3..old * 3 + 3]);
            transparency.push(alpha.get(old).copied().unwrap_or(255));
        }
        while transparency.last() == Some(&255) {
            transparency.pop();
        }
        visit(Candidate {
            pixels: remap_rows(image.rows, &lut),
            color: ColorType::Indexed,
            colors,
            alpha: transparency,
        })?;
    }
    Ok(())
}

pub(super) fn expanded(image: &RowImage<'_>) -> Option<Candidate> {
    let palette = image.palette.unwrap();
    let alpha = image.transparency.unwrap_or_default();
    let gray = palette
        .as_chunks::<3>()
        .0
        .iter()
        .all(|c| c[0] == c[1] && c[1] == c[2]);
    let transparent = alpha.iter().any(|&a| a != 255);
    let channels = (if gray { 1 } else { 3 }) + usize::from(transparent);
    let count = image.width as usize * image.height as usize;
    if count * channels > 32768 {
        return None;
    }
    let mut pixels = Vec::with_capacity(count * channels);
    for &index in image.rows.iter().copied().flatten() {
        let index = index as usize;
        pixels.extend_from_slice(&palette[index * 3..index * 3 + if gray { 1 } else { 3 }]);
        if transparent {
            pixels.push(alpha.get(index).copied().unwrap_or(255));
        }
    }
    Some(Candidate {
        pixels,
        color: match (gray, transparent) {
            (true, false) => ColorType::Grayscale,
            (true, true) => ColorType::GrayscaleAlpha,
            (false, false) => ColorType::Rgb,
            (false, true) => ColorType::Rgba,
        },
        colors: Vec::new(),
        alpha: Vec::new(),
    })
}

fn ezeng_order(weights: &[u64], count: usize) -> Vec<usize> {
    // Insert each color where it increases the total weighted index distance least.
    let mut pair = (0, 1, 0);
    for a in 0..count {
        for b in 0..a {
            if weights[a * count + b] > pair.2 {
                pair = (b, a, weights[a * count + b]);
            }
        }
    }
    let mut order = vec![pair.0, pair.1];
    let mut used = vec![false; count];
    used[pair.0] = true;
    used[pair.1] = true;
    // Each cut stores the weight of all placed pairs crossing that insertion gap.
    let mut cuts = vec![0, pair.2, 0];
    let mut placed_weights = vec![0u64; count];
    for i in 0..count {
        placed_weights[i] = weights[pair.0 * count + i] + weights[pair.1 * count + i];
    }
    while order.len() < count {
        let next = (0..count)
            .filter(|&i| !used[i])
            .max_by_key(|&i| (placed_weights[i], std::cmp::Reverse(i)))
            .unwrap();
        let row: Vec<_> = order.iter().map(|&i| weights[next * count + i]).collect();
        let mut prefix = vec![0u64; row.len() + 1];
        for (i, &weight) in row.iter().enumerate() {
            prefix[i + 1] = prefix[i] + weight;
        }
        let total = *prefix.last().unwrap();
        let mut distance: i128 = row
            .iter()
            .enumerate()
            .map(|(i, &weight)| (i + 1) as i128 * weight as i128)
            .sum();
        let mut best = (i128::MAX, 0);
        for p in 0..=order.len() {
            let cost = distance + cuts[p] as i128;
            if cost < best.0 {
                best = (cost, p);
            }
            if p < row.len() {
                distance += 2 * prefix[p] as i128 + row[p] as i128 - total as i128;
            }
        }
        cuts = (0..=order.len() + 1)
            .map(|q| {
                if q <= best.1 {
                    cuts[q] + prefix[q]
                } else {
                    cuts[q - 1] + total - prefix[q - 1]
                }
            })
            .collect();
        order.insert(best.1, next);
        used[next] = true;
        for (s, w) in placed_weights
            .iter_mut()
            .zip(&weights[next * count..][..count])
        {
            *s += *w;
        }
    }
    order
}

fn improve_order(order: &mut [usize], weights: &[u64]) {
    let count = order.len();
    // Symmetric weights and a zero diagonal let prefix sums account for
    // colors outside the exchanged positions. Only the interior needs a loop.
    let totals: Vec<i128> = weights
        .chunks_exact(count)
        .map(|r| r.iter().map(|&w| i128::from(w)).sum())
        .collect();
    let mut left = vec![0i128; count];
    let mut swaps = 2;
    while swaps >= 2 {
        swaps = 0;
        left.fill(0);
        for a in 0..count - 1 {
            for b in a + 1..(a + 51).min(count) {
                let (u, v) = (order[a], order[b]);
                let x = &weights[u * count..][..count];
                let y = &weights[v * count..][..count];
                let mut delta = (b - a) as i128 * (2 * (left[u] - left[v]) - totals[u] + totals[v]);
                for (i, &c) in order[a + 1..b].iter().rev().enumerate() {
                    delta += 2 * (i + 1) as i128 * (x[c] as i128 - y[c] as i128);
                }
                if delta < 0 {
                    order.swap(a, b);
                    swaps += 1;
                }
            }
            for (s, &w) in left.iter_mut().zip(&weights[order[a] * count..][..count]) {
                *s += i128::from(w);
            }
        }
    }
}

pub(super) struct Indexed {
    pub pixels: Vec<u8>,
    pub depth: BitDepth,
    pub colors: Vec<u8>,
    pub alpha: Vec<u8>,
}

pub(super) fn sort_by_luma(rows: &[&[u8]], colors: &[u8], alpha: &[u8]) -> Option<Indexed> {
    let mut used = [false; 256];
    for &index in rows.iter().copied().flatten() {
        used[usize::from(index)] = true;
    }
    let entries = colors.len() / 3;
    if used[entries..].contains(&true) {
        return None;
    }
    let mut order: Vec<_> = (0..entries).filter(|&i| used[i]).collect();
    order.sort_by_key(|&i| {
        let rgb = &colors[3 * i..];
        let luma = 54 * u16::from(rgb[0]) + 183 * u16::from(rgb[1]) + 19 * u16::from(rgb[2]);
        (
            alpha.get(i).copied().unwrap_or(255),
            std::cmp::Reverse(luma),
        )
    });
    if order.iter().copied().eq(0..entries) {
        return None;
    }
    let mut lut = [0; 256];
    let mut sorted = Vec::with_capacity(order.len() * 3);
    let mut transparency = Vec::with_capacity(order.len());
    for (new, old) in order.into_iter().enumerate() {
        lut[old] = new as u8;
        sorted.extend_from_slice(&colors[old * 3..old * 3 + 3]);
        transparency.push(alpha.get(old).copied().unwrap_or(255));
    }
    while transparency.last() == Some(&255) {
        transparency.pop();
    }
    Some(Indexed {
        pixels: remap_rows(rows, &lut),
        depth: BitDepth::Eight,
        colors: sorted,
        alpha: transparency,
    })
}

fn remap_rows(rows: &[&[u8]], lut: &[u8; 256]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(rows.len() * rows[0].len());
    for row in rows {
        pixels.extend(row.iter().map(|&v| lut[v as usize]));
    }
    pixels
}

pub(super) fn pack_indices(rows: &[&[u8]], depth: BitDepth) -> Vec<u8> {
    let bits = depth as usize;
    let per_byte = 8 / bits;
    let mut pixels = Vec::with_capacity((rows[0].len() * bits).div_ceil(8) * rows.len());
    for row in rows {
        let full = row.len() / per_byte * per_byte;
        match depth {
            BitDepth::One => pixels.extend(row.as_chunks::<8>().0.iter().map(|&group| {
                let bits = u64::from_le_bytes(group);
                (bits.wrapping_mul(0x8040_2010_0804_0201) >> 56) as u8
            })),
            BitDepth::Two => pixels.extend(
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&[a, b, c, d]| (a << 6) | (b << 4) | (c << 2) | d),
            ),
            BitDepth::Four => {
                pixels.extend(row.as_chunks::<2>().0.iter().map(|&[a, b]| (a << 4) | b))
            }
            _ => unreachable!(),
        }
        if full != row.len() {
            pixels.push(row[full..].iter().enumerate().fold(0, |byte, (i, &index)| {
                byte | (index << (8 - bits * (i + 1)))
            }));
        }
    }
    pixels
}

pub(super) fn try_gray_background(image: &RowImage<'_>) -> Option<Indexed> {
    if image.color != ColorType::Grayscale
        || image.depth != BitDepth::Eight
        || image.transparency.is_some()
        || image.width as usize * (image.height as usize) < 65_536
    {
        return None;
    }
    let w = image.width as usize;
    let background = image.rows[0][0];
    if background < 128 || background == 255 {
        return None;
    }
    // Look for light margins and brighter highlights within the page.
    let mut edges = 0;
    let mut same = 0;
    let mut brighter = 0;
    for y in 0..16 {
        let row_y = ((2 * y + 1) * u64::from(image.height) / 32) as usize;
        let row = image.rows[row_y];
        edges += usize::from(row[0] == background) + usize::from(row[w - 1] == background);
        for x in 0..16 {
            let v = row[((2 * x + 1) * u64::from(image.width) / 32) as usize];
            same += usize::from(v == background);
            brighter += usize::from(v > background);
        }
    }
    if edges < 24 || same < 32 || brighter < 4 {
        return None;
    }
    let mut present = [false; 256];
    for &v in image.rows.iter().copied().flatten() {
        present[v as usize] = true;
    }
    let mut colors = vec![background; 3];
    let mut lut = [0; 256];
    for v in (0..=255u8).rev() {
        if v != background && present[v as usize] {
            lut[v as usize] = (colors.len() / 3) as u8;
            colors.extend_from_slice(&[v; 3]);
        }
    }
    Some(Indexed {
        pixels: remap_rows(image.rows, &lut),
        depth: BitDepth::Eight,
        colors,
        alpha: Vec::new(),
    })
}

pub(super) fn try_index(image: &RowImage<'_>) -> Option<Indexed> {
    if image.depth != BitDepth::Eight || image.transparency.is_some() {
        return None;
    }
    let limit = match image.color {
        ColorType::Grayscale => 16,
        ColorType::Rgb | ColorType::Rgba => 256,
        _ => return None,
    };
    let count = image.width as usize * image.height as usize;
    if count < 256 {
        return None;
    }
    let mut colors = Vec::new();
    let mut alpha = Vec::new();
    let mut indices = Vec::with_capacity(count.min(16384));
    if image.color == ColorType::Grayscale {
        let mut lut = [u8::MAX; 256];
        for row in image.rows {
            for &gray in *row {
                let index = &mut lut[usize::from(gray)];
                if *index == u8::MAX {
                    let next = colors.len() / 3;
                    if next == limit {
                        return None;
                    }
                    *index = next as u8;
                    colors.extend_from_slice(&[gray; 3]);
                }
                indices.push(*index);
            }
        }
    } else {
        let mut keys = [0u32; 256];
        let mut slots = [u16::MAX; 512];
        let mut add = |rgba: [u8; 4]| {
            let key = u32::from_le_bytes(rgba);
            let mut slot = ((key ^ (key >> 16)).wrapping_mul(0x9e3779b1) >> 23) as usize;
            loop {
                let index = slots[slot] as usize;
                if index == u16::MAX as usize {
                    let next = alpha.len();
                    if next == limit {
                        return None;
                    }
                    slots[slot] = next as u16;
                    keys[next] = key;
                    colors.extend_from_slice(&rgba[..3]);
                    alpha.push(rgba[3]);
                    return Some(next as u8);
                }
                if keys[index] == key {
                    return Some(index as u8);
                }
                slot = (slot + 1) & 511;
            }
        };
        for row in image.rows {
            match (image.color, image.layout) {
                (ColorType::Rgb, crate::PixelLayout::Rgbx) => {
                    for &[r, g, b, _] in row.as_chunks::<4>().0 {
                        indices.push(add([r, g, b, 255])?);
                    }
                }
                (ColorType::Rgb, _) => {
                    for run in row.as_chunks::<3>().0.chunk_by(|a, b| a == b) {
                        let [r, g, b] = run[0];
                        indices.resize(indices.len() + run.len(), add([r, g, b, 255])?);
                    }
                }
                _ => {
                    for &rgba in row.as_chunks::<4>().0 {
                        indices.push(add(if rgba[3] == 0 { [0; 4] } else { rgba })?);
                    }
                }
            }
        }
    }
    let depth = match colors.len() / 3 {
        1..=2 => BitDepth::One,
        3..=4 => BitDepth::Two,
        5..=16 => BitDepth::Four,
        _ => BitDepth::Eight,
    };
    while alpha.last() == Some(&255) {
        alpha.pop();
    }
    if depth != BitDepth::Eight {
        let bits = depth as usize;
        let mut out = 0;
        for y in 0..image.height as usize {
            let row = y * image.width as usize;
            for x in (0..image.width as usize).step_by(8 / bits) {
                let mut byte = 0;
                for j in 0..(8 / bits).min(image.width as usize - x) {
                    byte |= indices[row + x + j] << (8 - bits * (j + 1));
                }
                indices[out] = byte;
                out += 1;
            }
        }
        indices.truncate(out);
    }
    Some(Indexed {
        pixels: indices,
        depth,
        colors,
        alpha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_palette_preserves_partial_alpha_and_implicit_opaque_entries() {
        let colors = [20, 30, 40, 11, 22, 33, 40, 40, 40, 220, 220, 220];
        let indexed = sort_by_luma(&[&[2, 3, 0, 3]], &colors, &[7, 42]).unwrap();
        assert_eq!(indexed.colors, [20, 30, 40, 220, 220, 220, 40, 40, 40]);
        assert_eq!(indexed.alpha, [7]);
        assert_eq!(indexed.pixels, [2, 1, 0, 1]);
    }

    #[test]
    fn gray_background_palette_preserves_all_shades() {
        let mut pixels = vec![200; 256 * 256];
        for row in pixels.chunks_exact_mut(256) {
            for (x, byte) in row.iter_mut().enumerate().take(224).skip(64) {
                *byte = x as u8;
            }
        }
        pixels[256..512].copy_from_slice(&std::array::from_fn::<_, 256, _>(|x| x as u8));
        let image = RowImage {
            width: 256,
            height: 256,
            color: ColorType::Grayscale,
            depth: BitDepth::Eight,
            layout: crate::PixelLayout::Packed,
            rows: &pixels.chunks_exact(256).collect::<Vec<_>>(),
            palette: None,
            transparency: None,
        };
        let indexed = try_gray_background(&image).unwrap();
        assert_eq!(indexed.colors.len(), 768);
        assert_eq!(&indexed.colors[..3], &[200; 3]);
        for (&index, &gray) in indexed.pixels.iter().zip(&pixels) {
            let offset = usize::from(index) * 3;
            assert_eq!(indexed.colors[offset..offset + 3], [gray; 3]);
        }
    }

    #[test]
    fn gray_palette_preserves_order_depth_and_row_padding() {
        let shades = [
            255, 0, 127, 1, 254, 128, 64, 32, 16, 8, 4, 2, 63, 190, 203, 250,
        ];
        for (count, depth, packed) in [
            (1, BitDepth::One, vec![0, 0, 0]),
            (2, BitDepth::One, vec![0x55, 0x55, 0]),
            (3, BitDepth::Two, vec![0x18, 0x61, 0x86, 0x18, 0x40]),
            (4, BitDepth::Two, vec![0x1b, 0x1b, 0x1b, 0x1b, 0]),
            (
                5,
                BitDepth::Four,
                vec![0x01, 0x23, 0x40, 0x12, 0x34, 0x01, 0x23, 0x40, 0x10],
            ),
            (
                16,
                BitDepth::Four,
                vec![0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0],
            ),
        ] {
            let row: Vec<_> = (0..17).map(|x| shades[x % count]).collect();
            let rows = vec![row.as_slice(); 16];
            let indexed = try_index(&RowImage {
                width: 17,
                height: 16,
                color: ColorType::Grayscale,
                depth: BitDepth::Eight,
                layout: crate::PixelLayout::Packed,
                rows: &rows,
                palette: None,
                transparency: None,
            })
            .unwrap();
            assert_eq!(indexed.depth, depth);
            assert_eq!(
                indexed.colors,
                shades[..count]
                    .iter()
                    .flat_map(|&v| [v; 3])
                    .collect::<Vec<_>>()
            );
            assert_eq!(indexed.pixels, packed.repeat(16));
            assert!(indexed.alpha.is_empty());
        }
    }

    #[test]
    fn gray_palette_rejects_the_seventeenth_shade() {
        for position in [16, 17 * 16 - 1] {
            let mut pixels: Vec<_> = (0..17 * 16).map(|i| (i % 16) as u8).collect();
            pixels[position] = 255;
            assert!(
                try_index(&RowImage {
                    width: 17,
                    height: 16,
                    color: ColorType::Grayscale,
                    depth: BitDepth::Eight,
                    layout: crate::PixelLayout::Packed,
                    rows: &pixels
                        .as_chunks::<17>()
                        .0
                        .iter()
                        .map(|row| row.as_slice())
                        .collect::<Vec<_>>(),
                    palette: None,
                    transparency: None,
                })
                .is_none()
            );
        }
    }

    #[test]
    fn rgb_runs_preserve_palette_order_and_pixel_count_across_rows_and_rgbx_padding() {
        let indices: Vec<u8> = (0..16)
            .flat_map(|y| (0..17).map(move |x| ((x / 3 + y * 3) % 32) as u8))
            .collect();
        let colors: Vec<u8> = (0..32u8).flat_map(|v| [v, v * 7, 255 - v]).collect();
        for (layout, step) in [
            (crate::PixelLayout::Packed, 3),
            (crate::PixelLayout::Rgbx, 4),
        ] {
            let mut pixels = Vec::new();
            for (i, &index) in indices.iter().enumerate() {
                let start = index as usize * 3;
                pixels.extend_from_slice(&colors[start..start + 3]);
                if step == 4 {
                    pixels.push(i as u8);
                }
            }
            let indexed = try_index(&RowImage {
                width: 17,
                height: 16,
                color: ColorType::Rgb,
                depth: BitDepth::Eight,
                layout,
                rows: &pixels.chunks_exact(17 * step).collect::<Vec<_>>(),
                palette: None,
                transparency: None,
            })
            .unwrap();
            assert_eq!(indexed.depth, BitDepth::Eight);
            assert_eq!(indexed.colors, colors);
            assert_eq!(indexed.pixels, indices);
            assert!(indexed.alpha.is_empty());
        }
    }

    #[test]
    fn packs_each_odd_width_row_and_preserves_partial_alpha() {
        let pixels: Vec<_> = (0..52)
            .flat_map(|_| {
                [
                    [1, 2, 3, 0],
                    [9, 8, 7, 0],
                    [4, 5, 6, 1],
                    [4, 5, 6, 255],
                    [1, 2, 3, 0],
                ]
            })
            .flatten()
            .collect();
        let indexed = try_index(&RowImage {
            width: 5,
            height: 52,
            color: ColorType::Rgba,
            depth: BitDepth::Eight,
            layout: crate::PixelLayout::Packed,
            rows: &pixels.chunks_exact(20).collect::<Vec<_>>(),
            palette: None,
            transparency: None,
        })
        .unwrap();
        assert_eq!(indexed.depth, BitDepth::Two);
        assert_eq!(indexed.colors, [0, 0, 0, 4, 5, 6, 4, 5, 6]);
        assert_eq!(indexed.alpha, [0, 1]);
        assert_eq!(indexed.pixels, [0b00000110, 0].repeat(52));
    }

    #[test]
    fn accepts_256_colors_and_rejects_the_257th() {
        let mut pixels: Vec<_> = (0..=255).flat_map(|v| [0, 1, v]).collect();
        pixels.extend([1, 1, 1]);
        for width in [256, 257] {
            let indexed = try_index(&RowImage {
                width,
                height: 1,
                color: ColorType::Rgb,
                depth: BitDepth::Eight,
                layout: crate::PixelLayout::Packed,
                rows: &[&pixels[..width as usize * 3]],
                palette: None,
                transparency: None,
            });
            if width == 256 {
                let indexed = indexed.unwrap();
                assert_eq!(indexed.depth, BitDepth::Eight);
                assert_eq!(indexed.pixels, (0..=255).collect::<Vec<u8>>());
                assert!(indexed.alpha.is_empty());
            } else {
                assert!(indexed.is_none());
            }
        }
    }
}
