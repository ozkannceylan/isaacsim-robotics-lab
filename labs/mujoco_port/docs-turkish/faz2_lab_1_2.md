# Faz 2: Kit-less Newton üzerinde Lab 1 ve Lab 2

Bu not, iki eklemli kare çizimi ile Menagerie UR5e küp çizimini kapsar. Aşağıdaki CPU sayıları Cloud Agent VM üzerinde ölçüldü. CUDA kapıları dizüstü RTX 4050 koşusuna kadar çalıştırılmadı.

## Kanıt kuralları

- `--device cuda`, Warp CUDA yoksa hata verir. Sessiz CPU geri dönüşü yoktur.
- Metrik JSON `solver_mode`, `overflow_count` ve cihaz adını kaydeder.
- Yeni testlerde CUDA temas sayısı, `mujoco_warp.get_data_into` ve host `qpos` / `joint_q` kontrolünden sonra `mjw_data.ncon` / `nacon` üzerinden okunur. Senkronize edilmemiş `solver.mj_data.ncon` taze kabul edilmez.
- CTRL_DIRECT, sıfır olmayan `ctrl` değerinin `qpos` değiştirmesiyle doğrulanır. Tek başına bir bayrak veya `ctrl_source` kanıt sayılmaz.
- `benchmark.py` grafiksiz ve grafikli adımlarda aynı işi ölçer: `write_ctrl` + çözücü adımı veya `capture_launch` + durum değişimi + taşma yenilemesi. PR #10 sondası `sim.step(ctrl)` ile yalnızca `solver.step(...)` ölçümünü karıştırdığı için bu not o sondadan hızlanma oranı aktarmaz.
- `gap=0.1` ve Menagerie sınıf adları yalnızca bu VM'de çalıştırılan komutların ham çıktısıyla raporlanır. CUDA `gap=0.1` çalıştırılmadı.

## Dizüstü komutları (RTX 4050)

İngilizce nottaki komutların aynısı kullanılır: `docs/phase2_labs_1_2.md`.

`ViewerGL.set_camera` yunus ve sapmayı derece olarak alır. Lab 1 `[0.15, 0.15, 0.0]` noktasına `[0.55, -0.85, 0.70]` ofsetinden bakar. Lab 2 N=1 `[0.15, 0.10, 0.40]` noktasına yaklaşık 1.46 m uzaklıktan bakar. N=16 küp telleri ve kamera, `state.body_q` taban konumuna ViewerGL `world_offsets` eklenerek çizilen robot konumlarını kullanır. `replicate` zaten `1.4 m` ızgarayla eşleşir; görüntüleyici dünyaları ikinci kez kaydırır. `FFMPEG_BIN` ve `FFMPEG_CODEC` kodlayıcıyı değiştirir.

## VM CPU sonuçları

`pytest labs/mujoco_port/tests/test_lab01_lab02.py -v --durations=10`: 17 geçti, 4 atlandı, 7.84 s. Atlananlar CUDA kapılarıdır. Lab 2 kapalı 16 parçalı küp yürüyüşünü kullanır; CPU N=1 koşusu 8001 adımdır. RMS 0.262 mm, tepe tork 19.33 Nm.

Ham tanı çıktısı:

- sınıflar: `visual=('visual',)`, `collider=('collision', 'eef_collision')`
- MuJoCo CPU `Q_HOME` `ncon`: `geom_gap=0` -> `0`; `geom_gap=0.1` -> `2`
- Newton CPU `Q_HOME` `ncon`: `geom_gap=0` -> `0`; `geom_gap=0.1` yazıp reset sonrası -> `1`
- Newton CPU UR5e `ctrl_source=[1, 1, 1, 1, 1, 1]`; `ctrl[0] += 0.25` ile 20 adım `qpos` farkı `0.042281` rad

CUDA `ncon`, CUDA `gap=0.1`, grafikli adım süresi ve PID başına VRAM çalıştırılmadı.

## Kapılar

| Lab | Kapı |
| --- | --- |
| Lab 1 | RMS `< 0.1 mm`, `overflow_count == 0` |
| Lab 2 N=1 | RMS `< 0.5 mm`, tepe tork `< 25 Nm`, `ncon == 0`, `overflow_count == 0` |
| Lab 2 N=16 | RMS `< 2.0 mm`, tepe tork `< 25 Nm`, `overflow_count == 0` |
