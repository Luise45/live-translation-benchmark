# Background Noise for Single-Factor Tests (XY-44)

This folder contains open-source background noise files for simulated audio stress tests.
The actual audio files (.wav, .zip) are **not** stored in the Git repository to keep the repository size small. They are downloaded locally via a script and mixed dynamically at
runtime (see Confluence concept: XY-44).

---

## 1. DEMAND Dataset
- **Title:** The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND):
  A database of multichannel environmental noise recordings
- **Authors:** Thiemann, J., Ito, N., & Vincent, E. (2013)
- **Source:** https://zenodo.org/records/1227121
- **License:** [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/)

### License terms (summary)
You are free to Share and Adapt this material, under the following terms:
- **Attribution** – You must give appropriate credit, provide a link to the license,
  and indicate if changes were made.
- **ShareAlike** – If you remix, transform, or build upon the material, you must
  distribute your contributions under the same license as the original.
- **No additional restrictions** – You may not apply legal terms or technological
  measures that restrict others from doing anything the license permits.

### How we comply
- **Changes made:** We downmix the original 16-channel recordings to mono and
  resample from 48 kHz / 16 kHz to 24 kHz for use in our benchmark pipeline.
- **ShareAlike handling:** Because we do **not** store pre-mixed derivative audio
  files in this repository, no derivative work is distributed via Git. Mixing is
  performed dynamically at runtime by the benchmark script (see `apply_stress.py`).
  If a derivative file is ever distributed outside this project, it must be released
  under CC BY-SA 3.0.
- **Attribution:** The authors, title, source, and license are listed above and
  must be retained in any downstream documentation.

---

## 2. MS-SNSD (Microsoft Scalable Noisy Speech Dataset)
- **Title:** A Scalable Noisy Speech Dataset and Online Subjective Test Framework
- **Authors:** Reddy, C. K. A., Gopal, V., & Cutler, R. (2019)
- **Source:** https://github.com/microsoft/MS-SNSD
- **Paper:** https://arxiv.org/abs/1909.08050
- **License:** MIT License (see full text below)

### Full MIT License Text
 MIT License

    Copyright (c) Microsoft Corporation.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE

### How we comply
- The full MIT license text is included above, as required by the license.
- The copyright notice ("Copyright (c) Microsoft Corporation") is retained.

---    

## 3. CHiME-3 Background Noise (Alternative)
- **Title:** CHiME-3 Multichannel Background Noise Recordings
- **Authors:** Barker, J., Marx, R., Vincent, E., & Watanabe, S. (2015)
- **Source:** https://zenodo.org/records/23571516
- **License:** [CC BY 4.0 International](https://creativecommons.org/licenses/by/4.0/)

### License terms (summary)
You are free to Share and Adapt this material, under the following terms:
- **Attribution** – You must give appropriate credit, provide a link to the license,
  and indicate if changes were made.
- **No additional restrictions** – You may not apply legal terms or technological
  measures that restrict others from doing anything the license permits.

### How we comply
- **Changes made:** We downmix the original 6-channel tablet microphone recordings
  to mono and resample to 24 kHz.
- **No ShareAlike:** Unlike DEMAND, CHiME-3 has no ShareAlike clause, so derivative
  files may be distributed under any license, as long as attribution is given.

---  

## 4. Freesound.org (Supplement)
- **Source:** https://freesound.org/
- **License:** CC0 1.0 Universal (Public Domain Dedication)
- **Attribution:** Not legally required, but we recommend crediting the original
  uploader for transparency.

### How we comply
- Files are used as-is or resampled to 24 kHz mono. No license obligations apply.

---

## Usage in this project
The files are **not** pre-mixed. Mixing is done dynamically by the benchmark script
at runtime (see `backend/app/benchmark/apply_stress.py`). This ensures:
1. No derivative audio files are distributed via Git (avoids DEMAND ShareAlike issues).
2. All benchmark candidates receive identical stress conditions (reproducibility).
3. The repository stays small (no multi-GB WAV files in Git history).

For questions about license compliance, contact the project maintainers.