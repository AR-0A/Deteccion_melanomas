from pathlib import Path
from collections import Counter
import statistics as stats
from PIL import Image

# =========================================================
# CONFIG: carpeta raíz del dataset
# =========================================================
ROOT = Path(r"C:/Usersa/aroac/Desktop/OneDrive - Universidad Alfonso X el Sabio/IA/Caso 1/Entrega/002.Cancer")

# Estructura esperada:
# ROOT/
#   train/
#     Benign/
#     Malignant/
#   test/
#     Benign/
#     Malignant/

SPLITS = ["train", "test"]
CLASSES = ["Benign", "Malignant"]
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(folder: Path):
    """Devuelve lista de paths de imagen dentro de folder (recursivo) filtrando por extensión."""
    if not folder.exists():
        return []
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXT]


def safe_get_size(img_path: Path):
    """Devuelve (w, h) o None si falla."""
    try:
        with Image.open(img_path) as im:
            return im.size  # (w, h)
    except Exception:
        return None


def summarize_sizes(sizes):
    """sizes: lista de (w,h). Devuelve stats por anchura, altura y área."""
    widths = [w for w, h in sizes]
    heights = [h for w, h in sizes]
    areas = [w * h for w, h in sizes]

    def _desc(arr):
        arr_sorted = sorted(arr)
        return {
            "min": arr_sorted[0],
            "median": int(stats.median(arr_sorted)),
            "max": arr_sorted[-1],
            "mean": round(stats.fmean(arr_sorted), 2),
        }

    return {
        "width": _desc(widths),
        "height": _desc(heights),
        "area_px": _desc(areas),
    }


def pct(part, total):
    return 0.0 if total == 0 else 100.0 * part / total


def main():
    print("=================================================")
    print("ANÁLISIS DEL DATASET (train/test + Benign/Malignant)")
    print(f"Raíz: {ROOT}")
    print("=================================================\n")

    # 1) Comprobación de estructura
    missing = []
    for sp in SPLITS:
        for cl in CLASSES:
            p = ROOT / sp / cl
            if not p.exists():
                missing.append(str(p))
    if missing:
        print("⚠️  Faltan estas carpetas esperadas:")
        for m in missing:
            print(" -", m)
        print("\nCorrige la ruta/estructura y vuelve a ejecutar.\n")
        return

    # 2) Conteos, extensiones, tamaños, corruptos
    results = {}
    all_ext_counter = Counter()

    for sp in SPLITS:
        results[sp] = {}
        for cl in CLASSES:
            folder = ROOT / sp / cl
            imgs = list_images(folder)

            ext_counter = Counter([p.suffix.lower() for p in imgs])
            all_ext_counter.update(ext_counter)

            sizes = []
            corrupt = []
            for p in imgs:
                sz = safe_get_size(p)
                if sz is None:
                    corrupt.append(p)
                else:
                    sizes.append(sz)

            results[sp][cl] = {
                "n_files": len(imgs),
                "n_ok": len(sizes),
                "n_corrupt": len(corrupt),
                "extensions": ext_counter,
                "sizes": sizes,          # guardamos por si quieres luego
                "corrupt_files": corrupt # paths
            }

    # 3) Print: conteos y balanceo
    for sp in SPLITS:
        n_b = results[sp]["Benign"]["n_files"]
        n_m = results[sp]["Malignant"]["n_files"]
        total = n_b + n_m

        print(f"--- {sp.upper()} ---")
        print(f"Total imágenes: {total}")
        print(f"  Benign:     {n_b}  ({pct(n_b, total):.2f}%)")
        print(f"  Malignant:  {n_m}  ({pct(n_m, total):.2f}%)")

        if n_m == 0:
            ratio = "∞ (0 malignant)"
        else:
            ratio = f"{n_b / n_m:.3f} (Benign/Malignant)"
        print(f"Ratio de clases: {ratio}")

        # corruptos
        c_b = results[sp]["Benign"]["n_corrupt"]
        c_m = results[sp]["Malignant"]["n_corrupt"]
        c_total = c_b + c_m
        if c_total:
            print(f"⚠️  Archivos corruptos/no-legibles: {c_total} (Benign={c_b}, Malignant={c_m})")
        else:
            print("Archivos corruptos/no-legibles: 0")

        # 4) Resoluciones
        sizes_all = results[sp]["Benign"]["sizes"] + results[sp]["Malignant"]["sizes"]
        if sizes_all:
            summary = summarize_sizes(sizes_all)
            print("Resolución (w,h) stats sobre imágenes válidas:")
            print(f"  width : min={summary['width']['min']}  mediana={summary['width']['median']}  max={summary['width']['max']}  media={summary['width']['mean']}")
            print(f"  height: min={summary['height']['min']} mediana={summary['height']['median']} max={summary['height']['max']} media={summary['height']['mean']}")
            print(f"  area(px): min={summary['area_px']['min']} mediana={summary['area_px']['median']} max={summary['area_px']['max']} media={summary['area_px']['mean']}")
        else:
            print("No pude leer tamaños (¿todas corruptas?).")

        print()

    # 5) Formatos globales
    print("--- FORMATOS (extensiones) ---")
    if all_ext_counter:
        for ext, c in all_ext_counter.most_common():
            print(f"{ext:>6}: {c}")
    else:
        print("No encontré imágenes con extensiones válidas.")
    print()

    # 6) Muestra de algunos corruptos (si los hay)
    corrupt_any = []
    for sp in SPLITS:
        for cl in CLASSES:
            corrupt_any += results[sp][cl]["corrupt_files"]

    if corrupt_any:
        print("--- EJEMPLOS DE ARCHIVOS CORRUPTOS / NO LEGIBLES (máx 10) ---")
        for p in corrupt_any[:10]:
            print(p)
        print()

    # 7) Conclusión “de diagnóstico” rápida
    print("=================================================")
    print("RESUMEN RÁPIDO")
    for sp in SPLITS:
        n_b = results[sp]["Benign"]["n_files"]
        n_m = results[sp]["Malignant"]["n_files"]
        total = n_b + n_m
        if total == 0:
            print(f"- {sp}: vacío")
            continue
        imbalance = max(n_b, n_m) / max(1, min(n_b, n_m))
        tag = "BALANCEADO" if imbalance < 1.5 else "DESBALANCEADO"
        print(f"- {sp}: {tag} (factor ≈ {imbalance:.2f})")
    print("=================================================")


if __name__ == "__main__":
    # Requiere: pip install pillow
    main()
