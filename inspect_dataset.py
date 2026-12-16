"""LANGKAH 0 - jalankan SEBELUM pelatihan, setelah zip Mendeley diekstrak ke config.DATA_DIR.
Mencetak struktur folder, contoh nama berkas + hasil parsing apel, brightness tiap panel (untuk
memastikan BLACK_PANEL), dan menyimpan gambar pratinjau panel + kotak ROI ke folder cache/preview/."""
import collections
from pathlib import Path
import numpy as np, cv2
import config as C, common as U

def main():
    root = Path(C.DATA_DIR)
    print(f"DATA_DIR = {root}  (ada: {root.exists()})")
    files = [p for p in root.rglob("*") if p.suffix.lower() in C.IMG_EXT]
    print(f"Total citra: {len(files)}")
    per_dir = collections.Counter(str(p.parent.relative_to(root)) for p in files)
    for d, n in sorted(per_dir.items())[:60]:
        print(f"  {n:5d}  {d}")
    if len(per_dir) > 60:
        print(f"  ... {len(per_dir) - 60} folder lain")
    print("\nContoh nama berkas & hasil parse (jenis, nomor apel):")
    for p in files[:: max(1, len(files) // 12)][:12]:
        print(f"  {p.relative_to(root)}  ->  {U.parse_apple(str(p.relative_to(root)))}")

    out = C.CACHE_DIR / "preview"; out.mkdir(parents=True, exist_ok=True)
    sizes = collections.Counter()
    for k, p in enumerate(files[:: max(1, len(files) // 6)][:6]):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]; sizes[(h, w)] += 1
        panels = U.split_panels(img)
        means = [round(float(q.mean()), 1) for q in panels]
        print(f"\n{p.name}: {w}x{h}, lebar%{C.N_PANELS}={w % C.N_PANELS}, brightness panel={means}")
        print(f"  panel tergelap = indeks {int(np.argmin(means))} (config.BLACK_PANEL={C.BLACK_PANEL})")
        vis = img.copy(); pw = w // C.N_PANELS
        for i in range(C.N_PANELS):
            cx, cy, half = C.ROI; side = int(round(2 * half * min(h, pw)))
            x0 = i * pw + int(cx * pw - side / 2); y0 = int(cy * h - side / 2)
            cv2.rectangle(vis, (x0, y0), (x0 + side, y0 + side), (0, 255, 0), 2)
            cv2.putText(vis, str(i), (i * pw + 5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imwrite(str(out / f"preview_{k}.jpg"), vis)
    print(f"\nUkuran citra: {dict(sizes)}")
    print(f"Pratinjau ROI disimpan di {out}. Ubah config.ROI sampai apel utuh di dalam kotak hijau "
          f"pada posisi tegak/terbalik/mendatar.")
    for task in ("ripeness", "sweetness"):
        try:
            root_t, meta = U.build_meta(task)
            print(f"\n[{task}] {len(meta)} citra | folder kelas: {sorted(meta.folder.unique())[:30]}")
            print(f"[{task}] apel per jenis: {U.apples_by_type(meta)}")
        except Exception as e:
            print(f"\n[{task}] MASALAH: {e}")

if __name__ == "__main__":
    main()
