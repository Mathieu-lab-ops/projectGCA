# Thoraxfoto’s augmenteren met CUDA

Dit programma maakt van elke thoraxfoto standaard drie varianten: een horizontale spiegeling en rotaties van −5° en +5°. Elke variant vertrekt van het originele beeld. De uitvoer behoudt de oorspronkelijke afmetingen en bestaat uit 16-bits grijswaarden-PNG’s.

## 1. Bouwen op Linux of WSL

Je hebt een NVIDIA-driver, de CUDA Toolkit met `nvcc`, een compatibele C++-compiler, CMake 3.18 of nieuwer, libpng 1.6 of nieuwer en Python 3 nodig. Op Ubuntu installeer je de algemene bouwtools met:

```bash
sudo apt install build-essential cmake libpng-dev python3
```

Voer de volgende opdrachten uit vanuit de map `cxr-augmentation`:

```bash
nvidia-smi
nvcc --version
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Als je lab-pc een GPU met compute capability **3.5** gebruikt, configureer dan met `-DCMAKE_CUDA_ARCHITECTURES=35`. Gebruik daarvoor de toolkit en hostcompiler op de lab-pc, zolang die `sm_35` ondersteunen. [NVIDIA documenteert de ondersteuning in CUDA 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-compiler-driver-nvcc/index.html#gpu-feature-list). Gebruik voor een andere GPU zo nodig de compute capability van die GPU.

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

Met `--angle -3 --angle 3` vervang je de standaardrotaties. De hoeken zijn gehele graden. Positieve hoeken draaien linksom. Met `--batch 1` beperk je het GPU-geheugenverbruik. Standaard verwerkt het programma maximaal vier opeenvolgende beelden met dezelfde afmetingen per batch. Met `--limit 2` verwerk je alleen de eerste twee beelden in alfabetische volgorde.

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

PNG-invoer en uitvoer en bufferallocatie vallen buiten de meting. In de benchmark telt elke transformatie haar eigen upload mee. Bij gewone uitvoering uploadt het programma een batch één keer en hergebruiken alle transformaties de invoer op de GPU. De benchmark controleert dat een spiegeling pixel voor pixel gelijk is en dat een rotatie hoogstens één grijswaarde verschilt.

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
