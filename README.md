# Thoraxfoto’s augmenteren met CUDA

Dit programma maakt van elke thoraxfoto standaard negen varianten. Het schrijft een horizontale spiegeling en rotaties van −5° en +5°. Het schrijft ook een lichtere en een donkerdere versie van het origineel en van elke rotatie. De uitvoer behoudt de oorspronkelijke afmetingen en bestaat uit 16-bits grijswaarden-PNG’s.

## 1. Bouwen op Linux of WSL

Je hebt een NVIDIA-driver, de CUDA Toolkit met `nvcc`, een compatibele C++17-compiler en de ontwikkelbestanden van libpng 1.6 of nieuwer nodig. Python 3 is nodig voor het downloadscript. Op Ubuntu kun je de algemene bouwtools installeren met:

```bash
sudo apt install build-essential libpng-dev python3
```

### Rechtstreeks met nvcc

Voer de volgende opdrachten uit vanuit de map `cxr-augmentation`. Deze methode werkt zonder CMake als `nvcc` de optie `-std=c++17` ondersteunt.

```bash
nvidia-smi
nvcc --version
mkdir -p build
nvcc -O3 -std=c++17 -DCXR_ENABLE_CUDA=1 --fmad=false \
  -Xcompiler=-ffp-contract=off -o build/cxr_augment \
  src/main.cpp src/png_io.cpp src/transform.cpp src/cuda_backend.cu -lpng
```

Voor de lab-GPU met compute capability **3.5** voeg je `-arch=sm_35` toe aan het `nvcc`-commando. De toolkit moet die architectuur ondersteunen. [NVIDIA documenteert de ondersteuning in CUDA 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-compiler-driver-nvcc/index.html#gpu-feature-list).

#### Fout: `png.h: No such file or directory`

Op Ubuntu of Debian installeer je de ontwikkelbestanden met `sudo apt install libpng-dev`. Voer daarna hetzelfde bouwcommando opnieuw uit.

Zonder `sudo` kun je de pakketten downloaden en lokaal uitpakken. Voer dit vanuit `cxr-augmentation` uit:

```bash
mkdir -p build/debs
(
  cd build/debs || exit 1
  apt download libpng-dev zlib1g-dev || exit 1
  for package in ./*.deb; do
    dpkg-deb -x "$package" ../deps || exit 1
  done
)
```

Bouw daarna met de uitgepakte headers en bibliotheken:

```bash
libdir="build/deps/usr/lib/$(g++ -print-multiarch)"
nvcc -O3 -std=c++17 -DCXR_ENABLE_CUDA=1 --fmad=false \
  -Xcompiler=-ffp-contract=off -Ibuild/deps/usr/include/libpng16 \
  -o build/cxr_augment src/main.cpp src/png_io.cpp src/transform.cpp \
  src/cuda_backend.cu "$libdir/libpng16.a" "$libdir/libz.a" -lm
```

Voeg ook hier `-arch=sm_35` toe als je lab-GPU compute capability 3.5 heeft. De twee `.a`-bestanden vervangen `-lpng` in dit commando.

### Met CMake

Als CMake 3.18 of nieuwer beschikbaar is, kun je ook zo bouwen:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Voor compute capability **3.5** voeg je `-DCMAKE_CUDA_ARCHITECTURES=35` toe aan het eerste CMake-commando.

## 2. Dataset ophalen

De [Montgomery County CXR-set](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html) bevat 138 gedeïdentificeerde frontale thoraxfoto’s. De [PNG-bestanden staan rechtstreeks op de NLM-site](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/CXR_png/index.html) en vereisen geen account.

```bash
python3 download_montgomery.py --count 8
```

De beelden komen in `data/montgomery/`. Met `--count 0` haal je de volledige set op. Als de machine geen internettoegang heeft, kun je de PNG-map kopiëren vanaf een ander toestel. Voor een eigen dataset volstaat een map met PNG’s. Het programma leest alleen bestanden direct in die map.

## 3. Variaties genereren

```bash
./build/cxr_augment data/montgomery output
```

Bijvoorbeeld voor `MCUCXR_0001_0.png` krijg je:

- `MCUCXR_0001_0_flip.png`
- `MCUCXR_0001_0_rot_-5.png`
- `MCUCXR_0001_0_rot_5.png`
- `MCUCXR_0001_0_overexposed.png`
- `MCUCXR_0001_0_underexposed.png`
- `MCUCXR_0001_0_rot_-5_overexposed.png`
- `MCUCXR_0001_0_rot_-5_underexposed.png`
- `MCUCXR_0001_0_rot_5_overexposed.png`
- `MCUCXR_0001_0_rot_5_underexposed.png`

Met `--angle -3 --angle 3` vervang je de standaardrotaties. De hoeken zijn gehele graden. Positieve hoeken draaien linksom. Met `--batch 1` beperk je het GPU-geheugenverbruik. Standaard verwerkt het programma maximaal vier opeenvolgende beelden met dezelfde afmetingen per batch. Met `--limit 2` verwerk je alleen de eerste twee beelden in alfabetische volgorde.

Met `--exposure 10` verlaag je de sterkte van beide belichtingsvarianten. De standaardwaarde is 20 en het bereik is 0 tot 50. Met `--exposure 0` schakel je de belichtingsvarianten uit. De standaardcurve verschuift middentonen maximaal 5% van het volledige grijswaardenbereik en bouwt de verschuiving af naar zwart en wit. Zo ontstaan er geen extra volledig zwarte of witte pixels door de belichtingsaanpassing.

## 4. CPU en GPU vergelijken

```bash
./build/cxr_augment data/montgomery output-benchmark --benchmark --limit 4 --batch 2 --runs 10
```

Het programma warmt de CPU- en GPU-versie per batch en transformatie eenmaal op. Daarna meet het beide versies meerdere keren en drukt het per transformatie de som van de batchgemiddelden af:

| Kolom | Wat wordt gemeten |
| --- | --- |
| `cpu_ms` | Transformatie op één CPU-thread |
| `kernel_ms` | Uitvoering van de kernel, gemeten met CUDA-events |
| `gpu_with_copies_ms` | Kopie naar de GPU, CUDA-aanroep en kopie terug naar de CPU |
| `speedup` | `cpu_ms / gpu_with_copies_ms`. Boven 1 is CUDA in deze meting sneller. |
| `max_pixel_difference` | Grootste absolute verschil tussen de CPU- en CUDA-uitvoer, op een schaal van 0 tot 65.535 |

PNG-invoer en uitvoer en bufferallocatie vallen buiten de meting. In de benchmark telt elke transformatie haar eigen upload mee. Bij gewone uitvoering uploadt het programma een batch één keer en hergebruiken alle transformaties de invoer op de GPU. De benchmark controleert dat spiegelingen en belichtingsvarianten van het origineel pixel voor pixel gelijk zijn. Bij een rotatie is het toegestane verschil één grijswaarde. Bij een rotatie met belichtingsaanpassing zijn dat twee grijswaarden.

Voor een vergelijking op de lab-pc kun je dezelfde beelden met `--batch 1`, `--batch 2` en `--batch 4` draaien. Noteer de GPU, de toolkitversie, het aantal beelden en de afmetingen bij je resultaten.

### Uitvoeren zonder GPU

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DCXR_ENABLE_CUDA=OFF
cmake --build build-cpu --parallel
./build-cpu/cxr_augment data/montgomery output-cpu --cpu
```

## Hoe de code werkt

- `src/main.cpp` leest de opties, groepeert beelden in batches en schrijft de uitvoer.
- `src/png_io.cpp` leest en schrijft PNG via libpng. Het behoudt 16-bits grijswaarden en zet 8-bits grijswaarden om met `waarde × 257`. RGB wordt omgezet naar grijswaarden.
- `src/cuda_backend.cu` bevat een kernel per transformatie. Elke thread schrijft één uitvoerpixel. De x- en y-dimensie van het grid volgen de beeldassen en de z-dimensie kiest het beeld binnen de batch.
- `src/transform.cpp` bevat de CPU-versie. De CPU- en GPU-rotatie delen de pixelberekening in `src/transform.hpp`. Voor elke uitvoerpixel wordt de positie in het bronbeeld berekend. Bilineaire interpolatie bepaalt de waarde uit vier naburige pixels. Posities buiten het beeld worden zwart.

Voor later gebruik bij phrase grounding moeten de coördinaten van bounding boxes of maskers dezelfde transformatie volgen. Controleer bij horizontale spiegeling ook beeldmarkeringen en tekst die links of rechts benoemt. Hou alle varianten van dezelfde patiënt bij elkaar bij het maken van een train-, validatie- of testsplit.
