# Faz 2: Kit-less Newton üzerinde Lab 1 ve Lab 2

Bu not, iki eklemli kare çizimi ile Menagerie UR5e küp çizimini kapsar. Aşağıdaki CPU sayıları Cloud Agent VM üzerinde ölçüldü. CUDA kapıları dizüstü RTX 4050 koşusuna kadar çalıştırılmadı.

## Kanıt kuralları

- `--device cuda`, Warp CUDA yoksa hata verir. Sessiz CPU geri dönüşü yoktur.
- Metrik JSON `solver_mode`, `overflow_count` ve cihaz adını kaydeder.
- Yeni testlerde CUDA temas sayısı, `joint_q` host kopyasından sonra `mjw_data.ncon` / `nacon` üzerinden okunur. `solver.mj_data.ncon` tek başına taze kabul edilmez.
- CTRL_DIRECT, sıfır olmayan `ctrl` değerinin `qpos` değiştirmesiyle doğrulanır. Tek başına bir bayrak veya `ctrl_source` kanıt sayılmaz.
- `benchmark.py` grafiksiz ve grafikli adımlarda aynı işi ölçer: `write_ctrl` + çözücü adımı veya `capture_launch` + durum değişimi + taşma yenilemesi. PR #10 sondası `sim.step(ctrl)` ile yalnızca `solver.step(...)` ölçümünü karıştırdığı için bu not o sondadan hızlanma oranı aktarmaz.

## Dizüstü komutları (RTX 4050)

İngilizce nottaki komutların aynısı kullanılır: `docs/phase2_labs_1_2.md`.

## Kapılar

| Lab | Kapı |
| --- | --- |
| Lab 1 | RMS `< 0.1 mm`, `overflow_count == 0` |
| Lab 2 N=1 | RMS `< 0.5 mm`, tepe tork `< 25 Nm`, `ncon == 0`, `overflow_count == 0` |
| Lab 2 N=16 | RMS `< 2.0 mm`, tepe tork `< 25 Nm`, `overflow_count == 0` |
