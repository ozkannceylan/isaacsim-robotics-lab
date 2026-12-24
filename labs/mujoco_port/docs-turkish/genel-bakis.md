# MuJoCo Port Genel Bakış

## Amaç

`labs/mujoco_port`, üç MuJoCo UR5e alıştırmasını Newton 1.9 üzerinde yeniden kurar ve Newton yoksa MuJoCo CPU yedek yolunu kullanır. Modeller yalnızca ilkel geometri içerir. CPU testleri için Pinocchio, mesh indirme veya bulut GPU gerekmez.

## Modeller

| Dosya | Rol |
| --- | --- |
| `models/ur5e.xml` | Altı eklemli ilkel UR5e, `dt=0.002`, zemin yok |
| `models/ur5e_probe.xml` | Aynı zincir ve 10 mm prob, `dt=0.001` |
| `models/scene_table.xml` | Prob robotu ve üst yüzeyi `z=0.17 m` olan masa |
| `models/scene_obstacles.xml` | Robot, `z=0.315 m` masa ve dört kaydırılmış kutu |

Robot dosyalarında zemin düzlemi yoktur. Newton, dünya çoğaltmasından sonra tek bir küresel zemin ekler. Sahne dosyaları `mujoco.MjModel.from_xml_path` ile yüklenebilsin diye tek bir düzlem tutar. `runtime.resolve_mjcf_with_includes`, `ModelBuilder.add_mjcf` öncesinde `<include>` etiketlerini, robot `<default>` bloğunu ve kol içi `<contact><exclude>` çiftlerini gömer. Bu dışlamalar eklemlerdeki kapsül öz-temaslarını kaldırır. Prob-masa ve kol-engel temasları açık kalır. Masa sahnesinin zaman adımı MJCF `<option>` değerinden okunur (`0.001 s`). Newton içe aktarımı `nsensor=0` gösterebilir; kuvvet demosu MJCF kuvvet sensörüne değil, prob/masa temas kuvvetine bakar.

## Denetleyiciler

- Küp çizimi, 0.18 m küp için tek bir kapalı eklem yörüngesi çözer ve her ortamı bir faz kaymasıyla indeksler. Yol üç kenarı yeniden izler ve başlangıç köşesine döner.
- Kuvvet masası masaya yaklaşır, ardından hibrit denetim uygular: XY empedansı, yön tutma ve 5 N temas kuvvetini düzenleyen PI döngüsü. Y taraması 20 s sürer; eşik ham kuvveti kullanır.
- Engel slalomu, eksene hizalı bir geçiş için çarpışmasız IK çözer, kapalı eklem uzayı kenarlarını RRT ile bağlar ve yolu PD artı yerçekimi telafisiyle izler.

## Arka uçlar

`make_backend(..., backend="newton")` `SolverMuJoCo` kurar. `backend="mujoco"` yerel `mujoco.mj_step` kullanır. `backend="auto"`, paket içe aktarılabiliyorsa Newton seçer. Açık `--backend newton` veya `--device cuda` isteği, o çalışma ortamı yoksa hata verir. Newton'un CPU MuJoCo çözücüsü tek dünyalıdır; `device="cpu"` ve `num_envs > 1` açık Newton isteğinde hata verir, `auto` arka uçta ise MuJoCo CPU yolunu kullanır. Newton geom ve gövde adları tam adla veya Newton'un eklediği `ad_<indeks>` sonekiyle eşlenir. Temas ölçümünden önce her dünya `mujoco_warp.get_data_into` ile eşitlenir. Çözücü MJCF tümleştiricisini (`RK4`) korur. CPU arka uçta `implicitfast` de küp RMSE değerini 10 mm altında ve ham 5 N bandını %85 üstünde tuttu. Newton adım süresi dizüstünde yeniden ölçülene kadar modeller `RK4` üzerinde kalır.

Başsız kayıt, yalnızca `--record-dir` verildiğinde `newton.viewer.ViewerGL(headless=True)` kullanır. Kareler depo dışında kalır.

## Doğrulama eşikleri

- FK hatası `< 1e-4 m`, Jacobian hatası `< 1e-3`, yerçekimi tork hatası `< 0.1 Nm`
- Küp RMSE `< 10 mm`
- Kuvvet izi, kararlı taramanın en az %85'inde bant içinde (`5 ± 1 N`), XY hatası `< 10 mm`
- Slalom engel teması `0`, eklem izleme RMS `< 0.05 rad`
