//! Small, static replay markers from the installed game's own object poses.
//! The animation bank supplies layer transforms, the build supplies textured
//! triangles. No game scripts run and no atlas coordinates are hardcoded.

use super::{
    charge, decode_ktex, output_dir, parse_ktex_header, read_zip_entry_bounded, reject_link,
    validate_stem, ExtractionBudget, KtexError, RgbaImage,
};
use byteorder::{LittleEndian as Le, ReadBytesExt};
use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use zip::ZipArchive;

type Result<T> = std::result::Result<T, KtexError>;

fn invalid(message: &str) -> KtexError {
    KtexError::Malformed(format!("object icon: {message}"))
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Result<&'a [u8]> {
    let (head, tail) = bytes
        .split_at_checked(len)
        .ok_or_else(|| invalid("truncated metadata"))?;
    *bytes = tail;
    Ok(head)
}

fn count(bytes: &mut &[u8], limit: usize) -> Result<usize> {
    let n = bytes.read_u32::<Le>()? as usize;
    if n > limit {
        return Err(invalid("record limit exceeded"));
    }
    Ok(n)
}

fn name<'a>(bytes: &mut &'a [u8]) -> Result<&'a str> {
    let len = count(bytes, 256)?;
    std::str::from_utf8(take(bytes, len)?).map_err(|_| invalid("invalid name"))
}

fn number(bytes: &mut &[u8]) -> Result<f32> {
    let value = bytes.read_f32::<Le>()?;
    if !value.is_finite() || value.abs() > 1_000_000.0 {
        return Err(invalid("invalid transform or vertex"));
    }
    Ok(value)
}

struct Layer {
    symbol: u32,
    frame: u32,
    transform: [f32; 6],
}

// Read just the selected pose from ANIM v4. These local builds store the
// front layer first. Painting from the back preserves the cutout outlines.
fn pose(mut bytes: &[u8], clip: &str, index: usize) -> Result<Vec<Layer>> {
    if take(&mut bytes, 8)? != b"ANIM\x04\0\0\0" {
        return Err(invalid("expected ANIM v4"));
    }
    take(&mut bytes, 12)?;
    for _ in 0..count(&mut bytes, 4096)? {
        let matched = name(&mut bytes)? == clip;
        take(&mut bytes, 9)?; // facing, bank, frame rate
        for i in 0..count(&mut bytes, 16_384)? {
            take(&mut bytes, 16)?; // clip bounds may differ from the selected build
            let events = count(&mut bytes, 4096)?;
            take(&mut bytes, events * 4)?;
            let layers = count(&mut bytes, 4096)?;
            let mut data = take(&mut bytes, layers * 40)?;
            if !matched || i != index {
                continue;
            }
            let mut result = Vec::with_capacity(layers);
            for _ in 0..layers {
                let symbol = data.read_u32::<Le>()?;
                let frame = data.read_u32::<Le>()?;
                take(&mut data, 4)?; // layer name
                let mut transform = [0.0; 6];
                for x in &mut transform {
                    *x = number(&mut data)?;
                }
                take(&mut data, 4)?; // z
                result.push(Layer {
                    symbol,
                    frame,
                    transform,
                });
            }
            return Ok(result);
        }
    }
    Err(invalid(&format!("missing pose {clip} frame {index}")))
}

struct Piece {
    symbol: u32,
    frames: Range<u32>,
    vertices: Range<usize>,
}

#[derive(Clone, Copy)]
struct Vertex {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
    page: usize,
}

struct Build<'a> {
    pages: Vec<&'a str>,
    pieces: Vec<Piece>,
    vertices: Vec<Vertex>,
}

fn build(mut bytes: &[u8]) -> Result<Build<'_>> {
    if take(&mut bytes, 8)? != b"BILD\x06\0\0\0" {
        return Err(invalid("expected BILD v6"));
    }
    let symbols = count(&mut bytes, 1024)?;
    let frames = count(&mut bytes, 4096)?;
    name(&mut bytes)?;
    let mut pages = Vec::new();
    for _ in 0..count(&mut bytes, 8)? {
        let file = name(&mut bytes)?;
        validate_stem(file)?;
        pages.push(file);
    }
    let mut pieces = Vec::with_capacity(frames);
    for _ in 0..symbols {
        let symbol = bytes.read_u32::<Le>()?;
        for _ in 0..count(&mut bytes, frames - pieces.len())? {
            let frame = bytes.read_u32::<Le>()?;
            let end = frame
                .checked_add(bytes.read_u32::<Le>()?)
                .ok_or_else(|| invalid("frame overflow"))?;
            take(&mut bytes, 16)?;
            let first = count(&mut bytes, 65_536)?;
            let len = count(&mut bytes, 65_536)?;
            if len % 3 != 0 {
                return Err(invalid("incomplete triangle"));
            }
            pieces.push(Piece {
                symbol,
                frames: frame..end,
                vertices: first..first + len,
            });
        }
    }
    let n = count(&mut bytes, 65_536)?;
    if pieces.len() != frames || pieces.iter().any(|p| p.vertices.end > n) {
        return Err(invalid("invalid symbol frame table"));
    }
    let mut vertices = Vec::with_capacity(n);
    for _ in 0..n {
        let x = number(&mut bytes)?;
        let y = number(&mut bytes)?;
        take(&mut bytes, 4)?; // z
        let u = number(&mut bytes)?;
        let v = 1.0 - number(&mut bytes)?; // KTEX decoder already flipped to top-down
        let page = number(&mut bytes)?;
        if !(0.0..=1.0).contains(&u)
            || !(0.0..=1.0).contains(&v)
            || page.fract() != 0.0
            || page < 0.0
            || page as usize >= pages.len()
        {
            return Err(invalid("invalid texture coordinates"));
        }
        vertices.push(Vertex {
            x,
            y,
            u,
            v,
            page: page as usize,
        });
    }
    Ok(Build {
        pages,
        pieces,
        vertices,
    })
}

const SIDE: usize = 192;

fn render(build: &Build<'_>, layers: &[Layer], textures: &[RgbaImage]) -> Result<RgbaImage> {
    let mut vertices = Vec::new();
    for layer in layers.iter().rev() {
        // Some banks include empty symbol frames for optional layers.
        let Some(piece) = build
            .pieces
            .iter()
            .find(|p| p.symbol == layer.symbol && p.frames.contains(&layer.frame))
        else {
            continue;
        };
        if vertices.len() + piece.vertices.len() > 65_536 {
            return Err(invalid("pose vertex limit exceeded"));
        }
        let [a, b, c, d, tx, ty] = layer.transform;
        for &v in &build.vertices[piece.vertices.clone()] {
            vertices.push(Vertex {
                x: a * v.x + c * v.y + tx,
                y: b * v.x + d * v.y + ty,
                ..v
            });
        }
    }
    let bounds = |coord: fn(&Vertex) -> f32| {
        vertices
            .iter()
            .map(coord)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
    };
    let (left, right) = bounds(|v| v.x);
    let (top, bottom) = bounds(|v| v.y);
    let span = (right - left).max(bottom - top);
    if !span.is_normal() || span <= 0.0 {
        return Err(invalid("empty pose"));
    }
    for pt in &mut vertices {
        let center = |x: f32| x / span * (SIDE - 4) as f32 + SIDE as f32 * 0.5;
        pt.x = center(pt.x - (left + right) * 0.5);
        pt.y = center(pt.y - (top + bottom) * 0.5);
    }
    let mut data = vec![0; SIDE * SIDE * 4];
    let mut work = 8_000_000;
    for &[a, b, c] in vertices.as_chunks::<3>().0 {
        if b.page != a.page || c.page != a.page {
            return Err(invalid("triangle spans texture pages"));
        }
        let image = &textures[a.page];
        // Assign a shared edge to only one triangle, even on translucent layers.
        let edge = |p: Vertex, q: Vertex, x: f32, y: f32| {
            (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x)
        };
        let det = edge(a, b, c.x, c.y);
        if det.abs() < 1e-5 {
            continue;
        }
        let inside = |weight: f32, p: Vertex, q: Vertex| {
            weight > 0.0 || (weight == 0.0 && ((p.y, p.x) < (q.y, q.x)) == (det > 0.0))
        };
        let extent = |x: f32, y: f32, z: f32| {
            x.min(y).min(z) as usize..(x.max(y).max(z).ceil() as usize).min(SIDE)
        };
        let xs = extent(a.x, b.x, c.x);
        let ys = extent(a.y, b.y, c.y);
        charge(&mut work, (xs.len() * ys.len()) as u64, "object raster")?;
        for y in ys {
            for x in xs.clone() {
                let weight = |p, q| edge(p, q, x as f32 + 0.5, y as f32 + 0.5) / det;
                let wa = weight(b, c);
                let wb = weight(c, a);
                let wc = weight(a, b);
                if !inside(wa, b, c) || !inside(wb, c, a) || !inside(wc, a, b) {
                    continue;
                }
                let sample = |v: f32, n: u32| ((v * n as f32) as u32).min(n - 1);
                let u = sample(a.u * wa + b.u * wb + c.u * wc, image.width);
                let v = sample(a.v * wa + b.v * wb + c.v * wc, image.height);
                let src = (v * image.width + u) as usize * 4;
                let dst = (y * SIDE + x) * 4;
                // Build textures carry premultiplied colour. Composite before
                // converting back to straight alpha for the browser.
                let remaining = 255 - u16::from(image.data[src + 3]);
                for j in 0..4 {
                    let back = (u16::from(data[dst + j]) * remaining + 127) / 255;
                    data[dst + j] = image.data[src + j].saturating_add(back as u8);
                }
            }
        }
    }
    // Broken walls retain almost-transparent pixels where the intact wall
    // used to stand. Center the visible rubble on the actual replay position.
    let (mut x0, mut y0, mut x1, mut y1) = (SIDE, SIDE, 0, 0);
    for (i, px) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let alpha = u16::from(px[3]);
        if alpha < 12 {
            *px = [0; 4];
            continue;
        }
        for channel in &mut px[..3] {
            *channel = ((u16::from(*channel) * 255 + alpha / 2) / alpha).min(255) as u8;
        }
        let (x, y) = (i % SIDE, i / SIDE);
        x0 = x0.min(x.saturating_sub(2));
        y0 = y0.min(y.saturating_sub(2));
        x1 = x1.max(x + 3);
        y1 = y1.max(y + 3);
    }
    if x0 >= x1 || y0 >= y1 {
        return Err(invalid("transparent pose"));
    }
    let image = RgbaImage {
        width: SIDE as u32,
        height: SIDE as u32,
        data,
    };
    Ok(image.crop(x0 as u32, y0 as u32, x1 as u32, y1 as u32))
}

fn archive(root: &Path, stem: &str) -> Result<Option<ZipArchive<File>>> {
    let path = root.join(format!("{stem}.zip"));
    reject_link(&path)?;
    if !path.try_exists()? {
        return Ok(None);
    }
    let metadata = path.metadata()?;
    if !metadata.is_file() || metadata.len() > super::MAX_ZIP_ENTRY_BYTES {
        return Err(invalid(&format!("unsafe or oversized {stem} archive")));
    }
    ZipArchive::new(File::open(path)?)
        .map(Some)
        .map_err(|e| invalid(&format!("cannot open {stem}: {e}")))
}

fn entry(zip: &mut ZipArchive<File>, key: &str, budget: &mut ExtractionBudget) -> Result<Vec<u8>> {
    read_zip_entry_bounded(zip, key, budget)?.ok_or_else(|| invalid(&format!("missing {key}")))
}

pub(super) fn extract(
    data: &Path,
    output: &Path,
    budget: &mut ExtractionBudget,
) -> Result<BTreeMap<String, String>> {
    let mut icons = BTreeMap::new();
    let root = data.join("anim");
    reject_link(&root)?;
    if !root.is_dir() {
        return Ok(icons);
    }
    let dir = output.join("objects");
    output_dir(&dir)?;
    // Only visit the specific archives needed by replay objects with no map
    // image. Missing archives are normal in a partial / dedicated server install.
    let mut extract = |stem: &str, bank: &str, poses: &[(&str, &str, usize)]| -> Result<()> {
        let Some(mut zip) = archive(&root, stem)? else {
            return Ok(());
        };
        let anim = if bank != stem {
            let Some(mut bank) = archive(&root, bank)? else {
                return Ok(());
            };
            entry(&mut bank, "anim.bin", budget)?
        } else {
            entry(&mut zip, "anim.bin", budget)?
        };
        let bytes = entry(&mut zip, "build.bin", budget)?;
        let build = build(&bytes)?;
        let mut textures = Vec::new();
        for page in &build.pages {
            let bytes = entry(&mut zip, page, budget)?;
            let (header, _) = parse_ktex_header(&bytes)?;
            let mip = usize::from(header.mips.len() > 1 && header.mips[0].width >= 1024);
            budget.pixels(header.mips[mip])?;
            textures.push(decode_ktex(&bytes, mip)?);
        }
        for &(key, clip, index) in poses {
            charge(&mut budget.sprites, 1, "sprites")?;
            charge(
                &mut budget.crop_pixels,
                (SIDE * SIDE) as u64,
                "cropped pixels",
            )?;
            let layers = pose(&anim, clip, index)?;
            let image = render(&build, &layers, &textures)
                .map_err(|e| invalid(&format!("{key} ({stem}/{clip}): {e}")))?;
            image.write_png(&dir.join(format!("{key}.png")))?;
            icons.insert(key.to_owned(), format!("objects/{key}.png"));
        }
        Ok(())
    };

    for pillar in [
        "pillar_ruins",
        "pillar_cave",
        "pillar_cave_rock",
        "pillar_cave_flintless",
        "pillar_stalactite",
        "pillar_algae",
    ] {
        extract(pillar, pillar, &[(pillar, "idle", 0)])?;
    }
    for wall in ["wall_ruins", "wall_ruins_2"] {
        extract(
            wall,
            "wall",
            &[
                (wall, "fullA", 0),
                (&format!("{wall}_threequarter"), "threequarter", 0),
                (&format!("{wall}_half"), "half", 0),
                (&format!("{wall}_onequarter"), "onequarter", 0),
                (&format!("broken{wall}"), "broken", 0),
            ],
        )?;
    }
    for (key, bank) in [
        ("fissure", "nightmare_crack_upper"),
        ("fissure_lower", "nightmare_crack_ruins"),
    ] {
        extract(
            bank,
            bank,
            &[
                (key, "idle_closed", 0),
                (&format!("{key}_open"), "idle_open", 0),
            ],
        )?;
    }
    extract(
        "rock_ruins",
        "rock_ruins",
        &[
            ("ruins_cavein_obstacle_rubble_fx", "break_small", 12),
            ("ruins_cavein_obstacle_rubble_fx_big", "break_big", 12),
        ],
    )?;
    for (key, stem, clip, frame) in [
        (
            "ground_chunks_breaking",
            "ground_chunks_breaking",
            "idle",
            4,
        ),
        ("cavelight", "cave_exit_lightsource", "idle_loop", 0),
        (
            "ruinsnightmare_horn_attack",
            "shadow_insanity3_basic",
            "horn_atk",
            0,
        ),
        ("spider_web_spit", "spider_spit", "idle", 0),
        ("bishop_charge", "bishop_attack", "idle", 0),
        ("monkeyprojectile", "monkey_projectile", "idle", 0),
        ("bishop_targeting_fx", "bishop", "reticule_loop", 0),
        ("bishop_charge2_fx", "wx78_taser_blast_fx", "crackle_hit", 9),
        (
            "minotaur_blood_big",
            "rook_rhino_blood_big_fx",
            "blood_drop",
            12,
        ),
        ("houndfire", "fire", "level2", 0),
        ("sporecloud", "sporecloud", "sporecloud_loop", 0),
    ] {
        extract(stem, stem, &[(key, clip, frame)])?;
    }
    for (key, stem, bank, idle) in [
        (
            "werepig",
            "werepig_build",
            "werepig_basic",
            "were_idle_loop",
        ),
        (
            "frankenpig",
            "pig_frankenswine_build",
            "ds_pig_halloween",
            "halloween_idle_loop",
        ),
        (
            "bunnyman_beardlord",
            "manrabbit_beard_build",
            "manrabbit_beard_basic",
            "beard_idle_loop",
        ),
        (
            "monkey_nightmare",
            "kiki_nightmare_skin",
            "kiki_basic",
            "idle_loop",
        ),
        (
            "lightninggoat_charged",
            "lightning_goat_shocked_build",
            "lightning_goat_basic",
            "idle_loop",
        ),
    ] {
        extract(stem, bank, &[(key, idle, 0)])?;
    }
    Ok(icons)
}
