# Faz 3: Kit-less Newton üzerinde Lab 3 ve Lab 4

Bu not, `mujoco-robotics-lab` Lab 3 ve Lab 4 kaynaklarını `bccdbd146f527fa58d1519001f0df5197b3d49fa` noktasından Faz 2 Newton / MuJoCo CPU yığınına taşır. Pinocchio, coal ve TOPP-RA yerine MuJoCo 4.1.0 analitik FK / Jacobian / yerçekimi, MuJoCo geometri çarpışma kontrolleri ve Lab 4 quintic zamanlama yedeği kullanılır.

Sabitlenen Lab 3 kaynağı, 5 N masa temaslı hibrit kuvvet kontrolü ve sabit kuvvetli çizgi izleme bitirme görevidir. Lab 4, dört kademeli masa kutusu arasından RRT* slalomudur.

## Kaynak laboratuvarlardan alınan özellikler

Lab 3, Menagerie UR5e + Robotiq 2F-85 modelini `attachment_site` üzerinde `2f85_` önekiyle bağlar. Zaman adımı `0.001` saniyedir. Masa `[0.45, 0.0, 0.30]` konumunda, yarı boyut `[0.30, 0.40, 0.015]` olduğu için yüzey `z=0.315` olur. Kıskaç sitesi `DEFAULT_APPROACH_HEIGHT = 0.5908` yüksekliğinden başlar. Yaklaşma `0.05 m/s` hızla, `Kp=800`, `Kd=80` kartezyen empedansla iner. Temas, EMA süzgeçli EE-masa kuvveti (`alpha=0.2`) `0.5 N` değerini aşınca kurulur. Hibrit kontrol `F_desired=5 N` değerini `K_fp=5`, `K_fi=10` ve `K_dz=30` ile tutar. Sabit tutuş `Kp=500`, `Kd=50` kullanır. Çizgi izleme `[0.40, 0] -> [0.45, 0]` için `1.5 s` yerleşme, `6 s` quintic iz ve `1 s` tutuş uygular; kazançlar `Kp=2000`, `Kd=100` olur.

Lab 3 kapıları:

- Tutuş: ortalama kuvvet `5 N` değerine `1 N` içinde, yerleşmiş örneklerin `>%90` kadarı `5±1 N` bandında, en büyük XY hata `<5 mm`
- Çizgi izleme: iz örneklerinin `>%90` kadarı `5±1 N` bandında, en büyük XY izleme hatası `<5 mm`

Lab 4 aynı kol ve masaya dört kutu ekler. Dokuz kartezyen ara nokta `z=0.56` düzleminde `[0.32, -0.30]` başlangıcından `[0.76, 0.00]` çıkışına gider. RRT* adımı `0.16`, hedef yanlılığı `0.20`, yeniden bağlama yarıçapı `0.90`, hedef toleransı `0.10`, `max_iter=2000` ve tohumlar `(42, 17, 7, 100, 200, 333, 500)` olur. Kısayol `220` yineleme kullanır. En küçük kutu açıklığı `0.03 m` dir. Hız ve ivme limitleri `0.18` ve `0.14` ile ölçeklenir. Yürütme `Kp=400`, `Kd=40` eklem PD + yerçekimidir.

Lab 4 kapıları: RMS izleme `<0.05 rad`, son eklem hatası `<0.10 rad`, en küçük açıklık `>=0.03 m`, hedef EE hatası `<0.02 m`, sıfır engel teması, `overflow_count==0`.

## Kuvvet, çarpışma ve Newton yükleme

Temas kuvveti, `wrist_3_link` ve tüm `2f85_` gövdeleri için Lab 3 `mj_contactForce` normal toplamıdır. Menagerie konum servoları canlı `actuator_length` ve `actuator_velocity` ile terslenir. `mj_step` sonrasında güncel `qpos` / `qvel` kullanmak farklı bir örnektir; aktüatör alanları hâlâ önceki iletim durumunu tutar.

Çarpışma gerçeği yürütülen MuJoCo geometrisidir. CUDA temas sayısı `mjw_data.nacon` üzerinden okunur. Warp aktüatör kuvveti `mjw_data.qfrc_actuator.numpy()` ile alınır.

Newton sahneyi `builder.add_mjcf(str(bundle.xml_path), ...)` ile yükler. Çarpıştırıcı sınıfları `('2f85_collision', '2f85_pad_box1', '2f85_pad_box2', 'collision', 'eef_collision')` olur. Sınıfsız masa, zemin ve kutu geomları için ViewerGL `ShapeFlags.VISIBLE` ayarlar. Kaplama kökeni `state.body_q + viewer.world_offsets` kullanır. `--device cuda`, Warp CUDA yoksa hata verir.

Newton, Robotiq kapalı döngülerini ek küresel koordinatlara çevirir (`joint_q` uzunluğu 22, MuJoCo `nq=14`). Lab 3/4 bu yüzden SolverMuJoCo host `qpos` / `qvel` değerlerini okur ve yazar; reset MuJoCo 14 vektörünü Newton menteşe önekine yazar.

## Dizüstü komutları (RTX 4050)

İngilizce nottaki komutların aynısı kullanılır: `docs/phase3_labs_3_4.md`.

`--render-mp4` kaydı ayrı bir süreçte okur ve yalnızca ViewerGL kullanır. `FFMPEG_BIN` ve `FFMPEG_CODEC` kodlayıcıyı değiştirir. Windows `.cmd` / `.bat` sarmalayıcıları `shared/ffmpeg_encode.py` ve `is_windows()` ile `cmd /c` üzerinden çalışır.

## VM CPU sonuçları

Cloud Agent VM üzerinde ölçüldü (`solver_mode=mujoco_cpu`, CUDA sürücüsü yok):

| Koşu | Sonuç |
| --- | --- |
| Lab 3 tutuş | ortalama `4.888 N`, bant içi `99.96%`, en büyük XY `3.61 mm`, geçti |
| Lab 3 çizgi | ortalama `5.002 N`, bant içi `94.32%`, en büyük XY `1.69 mm`, temas `4.823 s`, geçti |
| Lab 4 slalom | RMS `0.00058 rad`, son hata `0.00015 rad`, en küçük açıklık `0.03045 m`, hedef `0.00014 m`, engel teması `0`, planlama `92.3 s`, süre `67.35 s`, geçti |

CUDA kapıları çalıştırılmadı: `--device cuda` çağrısı `CUDA device requested but warp.is_cuda_available() is false` hatası verdi.
