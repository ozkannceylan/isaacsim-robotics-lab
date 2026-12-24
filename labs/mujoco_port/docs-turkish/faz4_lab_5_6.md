# Faz 4: Kit-less Newton üzerinde Lab 5 ve Lab 6

Bu not, `mujoco-robotics-lab` Lab 5 ve Lab 6 kaynaklarını `bccdbd146f527fa58d1519001f0df5197b3d49fa` noktasından Faz 3 Newton / MuJoCo CPU yığınına taşır. Pinocchio, coal ve TOPP-RA Windows yolunda yoktur. Analitik FK, Jacobian, yerçekimi, çarpışma kontrolleri ve quintic zamanlama MuJoCo 4.1.0 ile Lab 4 planlayıcı yardımcılarından gelir.

## Kaynak laboratuvarlardan alınan özellikler

Lab 5 kaynak masa ve küpü korur. Masa `[0.45, 0.0, 0.300]` konumunda, yarı boyut `[0.35, 0.45, 0.015]` olduğu için yüzey `z=0.315` olur. Kavrama küpü 40 mm, kütle `0.15`, sürtünme `1.5`, `condim=4` ve Box A `[0.35, 0.20, 0.335]` konumundadır. Bırakma hedefi Box B `[0.35, -0.20, 0.335]` olur. Ön kavrama açıklığı `0.15 m` dir. Eklem empedansı `Kp=400`, `Kd=40` kullanır. Kartezyen empedans `Kp=600`, `Kd=60` ve dönel `20 / 2` kullanır. Taşıma zamanlaması `0.22 / 0.15` ile ölçeklenir. Bırakma kapısı `30 mm` yanal hatadır.

Lab 6 kaynak çift kol düzenini korur. Sol taban orijinde, sağ taban `[1, 0, 0]` konumundadır ve her iki taban Menagerie yönelimini korur. Masa `[0.5, 0.0, 0.15]` konumunda, yarı boyut `[0.20, 0.30, 0.02]` olduğu için yüzey `z=0.17` olur. Taşıma kutusu yarı boyutu `[0.15, 0.075, 0.075]`, yoğunluk `296`, sürtünme `2.0` ve konum `[0.5, 0.0, 0.245]` olur. EE siteleri `pos=0 0.1 0` ve `quat=0.7071 -0.7071 0 0` kullanır. M1 kazançları `Kp=100`, `Kd=10` dur. M3 kazançları `Kp=500`, `Kd=50` dur. M4/M5 kazançları `Kp=300`, `Kd=40` dur. Taşıma `+Y` yönünde `0.20 m` dir. Kaldırma `0.15 m` dir. CLOSE mesafesi `-0.02 m` dir.

Lab 6 kapıları:

- M0: 12 hinge eklem, 12 aktüatör, her iki EE z ekseni aşağı bakar (`dot > 0.9`)
- M1: kararlı durum eklem hatası `< 0.001 rad`, hız `< 0.01 rad/s`
- M2: FK hatası `< 1 mm`, IK gidiş-dönüş `< 0.5 mm`
- M3: EE hatası `< 5 mm`, varış farkı `< 50 ms`, kutuya doğru EE z-dot `> 0.9`
- M4/M5: kaldırma `>= 13 cm`, `+Y` taşıma `>= 18 cm`, bırakma `dz < 3 cm`, dönme `< 10 deg`

## Uyarlamalar

Lab 5, kaynak özel paralel çene kıskacını `attachment_site` üzerinde `2f85_` önekiyle bağlanan Menagerie Robotiq 2F-85 ile değiştirir. IK, küp merkezinde `2f85_pinch` sitesini hedefler. Kıskaç açık `ctrl=0`, kapalı `ctrl=200` olur. `spec.attach` UR5e ebeveyn temas seçeneklerini (`impratio=1`, piramit koni) tutar. Lab 5, bağlama öncesinde Robotiq çocuk değerlerini ebeveyne yazar: eliptik koni ve `impratio=10`. Ped sürtünmesi kaynak pedlerle eşleşmek için `1.5` ve `condim=4` yapılır. CPU sürtünmeli kaldırma bu ayarlarla geçti.

Lab 6 kaynak kaynaklı taşımayı korur ve Robotiq kıskaç takmaz. İki Menagerie UR5e modeli `left_` ve `right_` önekleriyle bağlanır. Ebeveyn integratör `implicitfast` olur, böylece Menagerie çocuk integratörü korunur. Menagerie konum servoları 12 aktüatör için canlı `actuator_length` / `actuator_velocity` ile terslenir. Kaynak göreli poz, kaynak etkinleştirilmeden önce `eq_data` içine yazılır.

Newton gövde etiketleri öneklenir (`ur5e/worldbody/.../wrist_3_link`, çift kol sahnesinde `left_` / `right_`). Aramalar önek artı yaprak belirteciyle yapılır. Temas okumaları sıkı `solver.mj_model` kimliklerini kullanır. CUDA temas çiftleri Warp `mjw_data.contact.geom` kaynağından gelir. `qpos`, `qvel`, `actuator_length` ve `actuator_velocity` `mjw_data` üzerinden okunur. Host `get_data_into` adım başına bir kez önbelleğe alınır ve `ncon == 0` iken atlanır.

ViewerGL yeniden oynatma `shared/viewer_replay.py` kullanır. `grasp_box`, `box_geom`, `target_geom` ve Lab 6 `box` / `box_geom` görünür sahne şekilleri sayılır. `log_lines` yine `device=viewer.device` geçirir.

`NewtonFileSim.reset` artık serbest eklem kuaterniyonlarını ve açısal hızları `shared/floating_base.py` ile dönüştürür. Lab 3-4 sahnelerinde serbest eklem olmadığı için bu dönüşüm birimdir.

Lab 6 Newton / SolverMuJoCo `qpos` sırası sol kol, kutu serbest eklemi, sonra sağ koldur. Bundle sırası sol kol, sağ kol, sonra kutudur. Reset ve `get_qpos` / `get_qvel` eklem adına göre yeniden sıralar. Çözücü kaynak adları boştur, bu yüzden `left_grasp` / `right_grasp` bilek-kutu gövde çiftiyle çözülür.

Newton, çalışma zamanı MJCF zaman adımını geri yazmazsa SolverMuJoCo derlemesini `0.002 s` yapar. Lab 5 ve Lab 6 `dt=0.001` tutar. `NewtonFileSim` bu değeri artık bundle modelinden alır.

## Bu porttaki CPU kapı sayıları

Lab 5 kavrama-kaldırma: kapanış sırasında temas `True`, kaldırma kutu z `0.482 m`, `ncon_max=20`.
Lab 5 tam çevrim: kutu son konum `[0.350, -0.200, 0.335]`, yanal hata `0.59 mm` (kapı `30 mm`).
Lab 6 M1: en büyük eklem hatası `0.000284 rad`, en büyük hız `0.00194 rad/s`.
Lab 6 M2: FK hatası `0.000 mm`, IK gidiş-dönüş `0.078 mm`.
Lab 6 M3: EE hatası `0.098 / 0.061 mm`, varış farkı `3 / 1 ms`, z-dot `1.000 / 1.000`.
Lab 6 M4: kaldırma `14.1 cm`, `+Y` taşıma `21.7 cm`, bırakma `dz 0.028 cm`, dönme `0.97 deg`.

## RTX 4050 üzerinde CUDA doğrulaması

Bu VM'de Warp CUDA yoktur, bu yüzden `@pytest.mark.cuda` testleri atlanır. Windows dizüstünde Lab 5 kavrama-kaldırma süresinin çoğu temas adımlarında geçer. Tam Lab 5 çevrimi yaklaşık `38k` adımdır; Faz 3 CUDA maliyeti ek `get_data_into` kopyası olmadan kabaca `1-2 ms/adım` ise bu, planlama dışında yaklaşık `40-80 s` eder. Lab 6 M4 yaklaşık `18k` adımdır ve benzer bir CUDA bütçesinde bitmelidir. `--device cuda --graphed 1` yeniden çalıştırılıp `get_data_into_calls` değerinin temas adımı başına en fazla bir kaldığı doğrulanmalıdır.

CUDA üzerinde kaynak etkinleştirme host `eq_data` / `eq_active` yazar. Warp çalışma anındaki kaynak değişikliğini almazsa M4 taşıması için çözücü tarafında eşitlik yenilemesi gerekir. CPU MuJoCo taşıma kapılarını zaten geçti.
