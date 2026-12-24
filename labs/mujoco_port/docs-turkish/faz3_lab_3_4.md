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

Newton, Robotiq kapalı döngülerini ek küresel koordinatlara çevirir (`joint_q` uzunluğu 22, MuJoCo `nq=14`). Lab 3/4 bu yüzden MuJoCo sıralı durumu okur; reset MuJoCo 14 vektörünü Newton menteşe önekine yazar.

## CUDA temas kimlikleri ve host eşitleme

`skip_visual_only_geoms=True` sıkıştırılmış bir çözücü modeli üretir. Lab 3 masa sahnesinde paket modeli `ngeom=63`, `table_top=58` ve `2f85_right_pad1=42` iken `solver.mj_model` ile `mjw_model` `ngeom=29`, `table_top=24` ve `2f85_right_pad1=16` kullanır. Warp `mjw_data.contact.geom` bu sıkıştırılmış kimlikleri taşır. Lab 3 bu yüzden `ee_ids` ve `table_gid` değerlerini `sim.solver.mj_model` üzerinden (CPU arka uçta `sim.model`) çözer. Paket kimlikleri çözücü temaslarıyla karşılaştırılmaz. Newton gövde adları önekli olduğu için EE eşlemesi bu adların içindeki `wrist_3_link` ve `2f85_` belirteçlerini kabul eder. `read_contact_force_z`, `table_gid` veya bir temas geom kimliği modelin `ngeom` dışındaysa ya da `geom_bodyid` `nbody` dışındaysa hata verir. CUDA kuvvet okuması `mjw_data.contact.geom` kullanır; `get_data_into` host `geom1`/`geom2` alanlarını bozabilir.

`NewtonFileSim` her adımda artan bir `_step_seq` tutar. `reset()`, `solver_step()` ve grafikli adım sonrası bu sayaç artar. Eşitlenmiş `(mj_model, mj_data, contact_geoms)` anlık görüntüsü o sıra için önbelleğe alınır; `get_data_into` adım başına en fazla bir kez çalışır. CUDA `get_qpos()` / `get_qvel()` doğrudan `mjw_data.qpos` / `qvel` okur; şekil `(nworld, nq)` veya `(nq,)` olur. CUDA tork terslemesi aynı yolla `mjw_data.actuator_length` / `actuator_velocity` okur. `sync_sim_world` tazeliği ikinci bir host kopyası yerine `mjw_data.qpos` ile denetler. `live_ncon(sim)==0` iken Lab 3 kuvveti `0.0` döner ve Lab 4 engel teması listesi boş kalır; `get_data_into` çağrılmaz. RTX 4050 sondası ilk masa temasında `ncon_gpu == mj_data.ncon == 1` kaydetti; sıfır `nacon` serbest uzay kabul edilir.

Lab 3 ve Lab 4 JSON çıktıları artık `get_data_into_calls`, `wall_s`, `ms_per_step` ve `ncon_max` içerir. Bu değişiklikten sonra serbest uzay CUDA adımı `0` eşitleme, temas adımı en fazla `1` eşitleme göstermelidir.

`--graphed 1` Lab 2 ping-pong CUDA graflarını yakalamaya devam eder. Her grafikli başlatma `note_solver_step()` çağırır; önbellek önceki adımı sunamaz. Bu VM'de CUDA sürücüsü yoktur; SolverMuJoCo + Robotiq kapalı döngü graf yakalama burada çalıştırılmadı. Dizüstünde yakalama hata verirse `--graphed 0` kullanın; grafiksiz yol doğruluk yolu olarak kalır.

## Hızlı hareket CPU / Newton farkı

RTX 4050 sondası Lab 3'ü masaya yakın, kıskaç `z=0.4738` konumundan başlattı. Yaklaşma hedefi `DEFAULT_APPROACH_HEIGHT=0.5908` olduğu için kol temas olmadan hızla yukarı çıkar. Sonda en büyük EE farkını `52.26 mm`, son farkı `2.49 mm` ve en büyük kol eklem farkını `0.0597 rad` bildirdi.

Aynı 2000 adımlık açık çevrim yaklaşma bu VM'de yerel MuJoCo CPU ile `newton-cpu` arasında yeniden koşuldu. Masa teması oluşmadı. Sonuç: en büyük EE `52.21 mm`, son `2.54 mm`, en büyük kol `q` `0.0596 rad`. Aralık bu yüzden CUDA'ya özgü bir temas kimliği hatası değil, Newton ile yerel `mj_step` farkıdır.

Reset bunu açıklamaz. MuJoCo 14 vektörü Newton menteşe önekine yazıldıktan sonra `joint_q[:14]` ve host `qpos`, istenen poza yaklaşık `3e-8` içinde uyar. `newton-cpu` `mjw_data.qpos` kullanmaz (`use_mujoco_cpu=True`); CUDA `mjw_data` değerlerini yalnızca Warp çözücüde okur.

`spec.attach` hâlâ uyarır: `impratio` ebeveyn `1`, çocuk `10`, ebeveyn kalır; `cone` ebeveyn `0`, çocuk `1`, ebeveyn kalır. Hem derlenen paket modeli hem `solver.mj_model` `impratio=1` ve piramit koniyi korur. Uyarı CPU ve Newton'da ortaktır ve tek başına `52 mm` tepeyi açıklamaz. Kalan adaylar Newton kapalı döngü dönüşümü ve SolverMuJoCo tümleştirmesinin yerel MuJoCo'dan ayrılmasıdır. Fizik kazançları, `F_desired` ve kapı toleransları değiştirilmedi.

## Dizüstü komutları (RTX 4050)

İngilizce nottaki komutların aynısı kullanılır: `docs/phase3_labs_3_4.md`.

`--render-mp4` kaydı ayrı bir süreçte okur ve yalnızca ViewerGL kullanır. `FFMPEG_BIN` ve `FFMPEG_CODEC` kodlayıcıyı değiştirir. Windows `.cmd` / `.bat` sarmalayıcıları `shared/ffmpeg_encode.py` ve `is_windows()` ile `cmd /c` üzerinden çalışır.

Newton 1.9 `body_world_start` değerini dışlayıcı bitiş olarak saklar. Lab 3 masa modelinde `body_q.shape == (22, 7)` ve `body_world_start == [22, 22, 22]` olur. Lab 4 engel modelinde `body_q.shape == (26, 7)` ve `body_world_start == [26, 26, 26]` olur. `body_q[starts[0]]` bu yüzden `IndexError` verir. `shared/viewer_replay.py`, `starts[0]` değerini yalnızca `0 <= starts[0] < body_q.shape[0]` iken kullanır; aksi halde gövde `0` (`ur5e/worldbody/base`) seçilir ve `viewer.world_offsets[0, :3]` eklenir. Tekrar görünürlüğü `shape_label` kullanır: `*_visual` ağları ve sınıfsız masa / zemin / `box_` geomları `ShapeFlags.VISIBLE` alır. Robot çarpışma ağları gizli kalır; görsel uzuvlarla z-fighting oluşmaz.

## VM CPU sonuçları

Cloud Agent VM üzerinde ölçüldü (`solver_mode=mujoco_cpu`, CUDA sürücüsü yok):

| Koşu | Sonuç |
| --- | --- |
| Lab 3 tutuş | ortalama `4.888 N`, bant içi `99.96%`, en büyük XY `3.61 mm`, geçti |
| Lab 3 çizgi | ortalama `5.002 N`, bant içi `94.32%`, en büyük XY `1.69 mm`, temas `4.823 s`, geçti |
| Lab 4 slalom | RMS `0.00058 rad`, son hata `0.00015 rad`, en küçük açıklık `0.03045 m`, hedef `0.00014 m`, engel teması `0`, planlama `92.3 s`, süre `67.35 s`, geçti |

CUDA kapıları bu VM'de çalıştırılmadı: `--device cuda` çağrısı `CUDA device requested but warp.is_cuda_available() is false` hatası verdi. `@pytest.mark.cuda` Lab 3/4 denetimi burada otomatik atlanır.

## RTX 4050 CUDA sonuçları

`a7971397aa4192352218694eb7a02144b44e5ba0` sonrasında dizüstü RTX 4050 üzerinde ölçüldü:

| Koşu | Sonuç |
| --- | --- |
| Hedef pytest | `16 passed`, `1 skipped` (`test_cuda_request_fails_without_fallback`), `0 failed`, `98.34 s`; `test_cuda_lab3_contact_and_lab4_step_cost` `22.22 s` |
| Lab 3 tekrar sondası | `cuda_g0` `61.01 ms/adim`, `cuda_g1` `29.33 ms/adim`, `g0_vs_g1` `0.0 / 0.0`; `ncon=0` iken `get_data_into=0`, `ncon>0` iken en fazla `1` |
| Lab 4 serbest uzay sondası | `cuda_g0` `37.46 ms/adim`, `cuda_g1` `4.98 ms/adim`, `get_data_into=0` |
| Lab 3 tutuş CUDA `--graphed 1` | geçti, `wall_s=152.37` (`19.05 ms/adim`), ortalama `4.912 N`, bant içi `100.0%`, en büyük XY `2.97 mm`, overflow `0`, `ncon_max=2`, `get_data_into_calls=3180` |
| Lab 3 çizgi CUDA `--graphed 1` | geçti, `wall_s=302.53` (`22.81 ms/adim`), ortalama `5.004 N`, bant içi `99.78%`, en büyük XY `1.60 mm`, overflow `0`, `ncon_max=4`, `get_data_into_calls=7758` |
| Lab 4 slalom CUDA `--graphed 1` | geçti, planlama `561.73 s`, `wall_s=654.23` (`67850` CUDA adımı için yaklaşık `92.5 s`), süre `67.35 s`, RMS `0.001565 rad`, son `3.33e-5 rad`, hedef `0.000100 m`, en küçük açıklık `0.03066 m`, engel teması `0`, `ncon_max=0`, overflow `0`, `get_data_into_calls=0` |

İlk RTX 4050 MP4 denemesi `rendered_origin()` içinde `IndexError` ile düştü; `body_world_start[0]` değeri `body_count` idi. Dışlayıcı bitiş yedekinden sonra tanı kayıtları `lab03_hold.mp4` (`243` kare), `lab03_line.mp4` (`402` kare) ve `lab04_slalom.mp4` (`2057` kare) yazdı.
