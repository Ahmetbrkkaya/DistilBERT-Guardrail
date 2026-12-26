"""Konu 12 teslim kopyasını çevrimdışı denetler. Python 3.12, ek paket gerekmez."""
import re
import sys
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = {
    "DistilBERT-LICENSE.txt": "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
    "KAYNAK.txt": "b59e0e5236980bde73dd09e1068c198420922ec59efed01ceeff7b3b9eda6c10",
    "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
    "guard_42.safetensors": "dfe68f4d71ea733817fd5ba6d4fe0b7fd7092690c540b4b66028c8e15de0d7da",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
}
REQUIRED = ["README.md", "app.py", "requirements.txt", "requirements-demo.txt",
            "sonuclari_kontrol_et.py", "tests/test_egitim.py", "src/ciftler.py",
            "src/egitim.py", "src/grafikler.py", "src/yerel.py",
            "sonuclar/01_egitim.png", "sonuclar/03_esikler.png", "sonuclar/ortam.json"]


def main():
    if not __debug__:
        print("Python'u -O parametresi olmadan çalıştırın.")
        return 1
    errors = []
    for name in REQUIRED:
        if not (ROOT / name).is_file():
            errors.append(f"Eksik dosya: {name}")
    readme = ROOT / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8-sig")
        links = [s for s in re.findall(r"\]\(([^)]+)\)", text)
                 if not s.startswith(("https://", "http://", "#"))]
        for name in links:
            path = ROOT
            for part in Path(name).parts:
                if not path.is_dir() or part not in {p.name for p in path.iterdir()}:
                    errors.append(f"README bağlantısı bulunamadı: {name}")
                    break
                path = path / part
            else:
                if not path.is_file():
                    errors.append(f"Dosya bağlantısı geçersiz: {name}")
        if not links:
            errors.append("README içinde yerel dosya bağlantısı bulunamadı.")
        elif not errors:
            print(f"Kaynak dosyaları ve README içindeki {len(links)} yerel bağlantı doğrulandı.")
    if (ROOT / "sonuclari_kontrol_et.py").is_file():
        try:
            from sonuclari_kontrol_et import run
            run(ROOT / "sonuclar")
        except Exception as exc:
            errors.append(f"Ölçüm kontrolü başarısız: {type(exc).__name__} {exc}")
    if not (ROOT / "model").is_dir():
        errors.append("Model yok. Konu12_Model_42.zip içindeki model klasörünü app.py ile aynı dizine çıkarın.")
    else:
        for name, expected in MODEL.items():
            path = ROOT / "model" / name
            if not path.is_file():
                errors.append(f"Eksik dosya: model/{name}")
                continue
            with path.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != expected:
                    errors.append(f"Teslimdeki sürümden farklı dosya: model/{name}")
    if errors:
        for msg in errors:
            print("KONTROL:", msg)
        return 1
    print("TAMAM: Yerel dosyalar, kayıtlı ölçümler ve hazır model doğrulandı.")
    print("Uygulamayı ayrıca açın. Bu kontrol GitHub veya Drive erişimini sınamaz.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
