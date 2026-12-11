# Informe de integración: guantes hápticos SenseGlove Nova 2 + manos Inspire

**Proyecto:** teleoperación de manos robóticas Inspire FTP con guantes hápticos SenseGlove Nova 2
**Período:** noviembre – diciembre 2026
**Última actualización:** 10 de diciembre de 2026 (segunda sesión de pruebas con el equipo técnico)
**Estado:** en curso; la próxima sesión de pruebas es la semana que viene

---

## 1. Resumen

Durante este período se conectaron los guantes SenseGlove Nova 2 con las manos Inspire. El guante mueve los dedos de la mano robótica, y la mano robótica le devuelve al operador dos tipos de sensación:

- **Frenos (force feedback):** cuando un dedo de la Inspire queda trabado sobre un objeto, el guante frena el dedo correspondiente del operador.
- **Vibración:** cuando los sensores de tacto de la Inspire detectan contacto, vibran los motores del guante (puntas del pulgar e índice y palma).

Todos los parámetros de ajuste se agruparon en **perfiles numerados** (SG-000, SG-001, …). Así, cada prueba queda identificada y es repetible, y cada grabación de datos registra con qué perfil se hizo.

En la sesión del 4 de diciembre se cerraron estos temas:

| Tema | Resultado |
|---|---|
| Cierre del pulgar (pitch) | Corregido: el pulgar ahora cierra por completo |
| Latencia de los dedos | Aceptada por el equipo con el perfil SG-017 |
| Frenos | **Aprobados** por el equipo con el perfil SG-021 |
| Vibración | Funciona en teleoperación desde SG-031; en ajuste la sensación continua (SG-033) |
| Caída del driver del guante al arrancar | Causa encontrada y corregida el 10 de diciembre (ver 4.4, paso 11) |

---

## 2. Arquitectura del sistema

```
Guante Nova 2 ──(ROS 2, contenedor Docker)──► Teleoperación (xr_teleoperate) ──(DDS)──► Mano Inspire
      ▲                                                │                                    │
      │            frenos  ◄── fuerza de los motores ──┤◄────────── estado de la mano ───────┤
      └──────────  vibración ◄── sensores de tacto ────┘◄────────── tacto de la mano ────────┘
```

- **Driver del guante** (`senseglove_ros`): corre en un contenedor Docker con ROS 2 Jazzy. Publica la posición de los dedos y recibe comandos de freno y vibración.
- **Teleoperación** (`xr_teleoperate`): convierte la postura del guante en ángulos para la Inspire. Además calcula los frenos a partir de la fuerza de los motores de la Inspire, y la vibración a partir de sus sensores de tacto.
- **Mano Inspire**: recibe ángulos (0 = cerrado, 1000 = abierto) y publica estado (ángulo real, fuerza, temperatura, errores) y tacto.

---

## 3. Trabajo previo a la sesión de pruebas

### 3.1 Corrección de la escala de los frenos
El driver del guante y la teleoperación usaban escalas distintas para los frenos. Se unificó en 0–100 en todo el sistema; el driver la convierte internamente a la escala 0–1 del SDK de SenseGlove.

### 3.2 Mapeo del pulgar
Se corrigió la conversión de los movimientos del pulgar del guante (rotación y flexión) a los dos motores del pulgar de la Inspire. El rango se aprende solo, a partir del movimiento real del operador.

### 3.3 Sistema de perfiles
- Archivo de configuración: `teleop/config/senseglove_profiles.yaml`.
- Se elige con `--sg-profile SG-XXX` al lanzar la teleoperación.
- Cada perfil puede heredar de otro (`base:`) y cambiar solo lo necesario.
- El perfil usado queda guardado en cada episodio grabado.

### 3.4 Vibración desde el tacto de la Inspire
Se conectaron los sensores de tacto de la Inspire con los 4 motores de vibración del Nova 2:

| Zona de la Inspire | Motor del guante |
|---|---|
| Pulgar | Punta del pulgar |
| Índice | Punta del índice |
| Palma, lado índice | Palma, lado índice |
| Palma, lado meñique | Palma, lado meñique |

Del lado del guante se agregó un nodo nuevo (`vibration_levels_node`) que convierte niveles 0–100 en las formas de onda del Nova 2. También se corrigió el driver para que cada motor tenga su propio buffer, porque antes un motor pisaba el comando de otro.

### 3.5 Ajustes de fuerza y velocidad de la Inspire
Se puede configurar por perfil la fuerza máxima (`force_set`) y la velocidad (`speed_set`) de cada motor de la Inspire.

---

## 4. Sesión de pruebas del 4 de diciembre

### 4.1 Cierre del pulgar
- **Observación:** con el perfil base (SG-000), al cerrar el pulgar del guante el pulgar de la Inspire casi no cerraba. Ajustar la sensibilidad (SG-012 y SG-013) cambió poco.
- **Causa:** la flexión del pulgar se calculaba con la articulación de la base del pulgar. Esa articulación tiene un recorrido grande incluso con el pulgar abierto, y eso comprimía el rango útil.
- **Solución:** calcular el cierre con las dos articulaciones distales del pulgar (perfil SG-016).
- **Resultado:** el pulgar cierra por completo.

### 4.2 Latencia
- **Observación:** se notaba un retardo entre el movimiento del guante y el de la Inspire.
- **Cambios:** el ciclo de procesamiento pasó a 60 Hz y la Inspire a su velocidad máxima (perfil SG-017).
- **Resultado:** mejora leve. El límite principal es la velocidad física de los motores de la Inspire (unos 0,5 a 0,7 s por recorrido completo). El equipo aceptó este comportamiento.

### 4.3 Frenos
Hicieron falta varias iteraciones:

| Problema observado | Causa | Corrección | Perfil |
|---|---|---|---|
| Frenaba con la mano abierta | La fuerza negativa de los motores contra su tope de apertura se tomaba como contacto | Solo cuenta la fuerza de cierre | SG-018 |
| Frenaba a veces sin nada en la mano | La Inspire reporta fuerza al moverse rápido y al llegar a su tope de cierre | Frena solo si el dedo queda trabado: más abierto que lo pedido y quieto | SG-019 |
| Frenaba pero se podía seguir cerrando | El freno era proporcional a la fuerza, y en agarres normales la fuerza es baja | Freno al 100 % mientras el dedo esté trabado | SG-021 |
| El pulgar no frenaba y el freno se cortaba a ratos | El ruido del ángulo de la Inspire y las oscilaciones de fuerza del pulgar reiniciaban la detección | La detección mira una ventana de tiempo completa y el freno se mantiene hasta que el operador abre el dedo | SG-021 |

- **Verificación del hardware:** con un comando manual, el freno del pulgar del guante traba correctamente.
- **Resultado:** el equipo aprobó los frenos con **SG-021**:
  - no hay freno al abrir y cerrar la mano vacía;
  - el freno es firme al agarrar objetos, en el pulgar y en los demás dedos;
  - se suelta al abrir.

### 4.4 Vibración (en curso)

| Paso | Observación | Causa / acción |
|---|---|---|
| 1 | No vibraba nunca | La máquina del guante no tenía el nodo de vibración compilado. Se actualizó el código, se compiló y el nodo quedó corriendo |
| 2 | Al mandar los 4 motores juntos solo se sentía la palma | Probando de a un motor, los 4 funcionan. Las dos puntas juntas también vibran bien. Pero la palma tapa la sensación de la punta del dedo cuando vibran al mismo tiempo, aun con la palma al 30 % |
| 3 | — | Perfiles con la palma más suave (SG-025 a SG-027). En SG-028 la palma se calla mientras vibra alguna punta |
| 4 | Con SG-028 no vibraba al tocar objetos | El nivel de tacto quedaba fijo en un valor muy bajo (ruido de reposo): solo se leía la yema del dedo, y al agarrar el contacto cae en otras zonas |
| 5 | Pendiente de prueba | **SG-029**: lee todas las zonas del dedo (extremo, yema y falange) y resta automáticamente el valor de reposo medido al arrancar |

**Sesión del 10 de diciembre:**

| Paso | Observación | Causa / acción |
|---|---|---|
| 6 | Monitor de tacto con la mano derecha, apretando con un dedo | Los sensores funcionan: la yema del pulgar llega a unos 1400, la del índice a unos 1700 y la palma a unos 2100, sobre un reposo de 0 a 5. El extremo, la falange y la zona media del pulgar casi no marcaron |
| 7 | Después de soltar, la yema queda marcando entre 40 y 120 | Presión residual del sensor. Perfil **SG-030**: zona muerta 150, para que ese residuo no vibre |
| 8 | Teleoperación con SG-030: no vibra | El tacto llega al teleop y el reposo se mide bien. Hipótesis: en un agarre real la presión es mucho menor que al apretar con el dedo. Pendiente: medir con el monitor de tacto durante un agarre |
| 9 | El driver del guante izquierdo se caía al arrancar (`malloc(): unaligned tcache chunk detected`), aun reiniciando el contenedor | Se recompiló todo y volvió a arrancar, pero era una solución aparente (ver paso 11) |
| 10 | Monitor de tacto durante un agarre real de una botella | En un agarre real la yema del pulgar marca entre 1700 y 2500, el extremo del índice entre 500 y 1900 y su yema entre 250 y 300: valores muy por encima de la zona muerta. Aun así, con SG-030 el guante no vibró. Hipótesis: a 60 Hz cada comando nuevo reinicia la vibración antes de que llegue a sentirse. Perfil **SG-031**: comandos de vibración a 10 Hz |
| 11 | El driver volvió a caerse al arrancar, ahora en el guante derecho | **Causa encontrada con valgrind** (herramienta que detecta accesos inválidos a memoria): el paquete que crea el objeto del guante (`senseglove_hardware_builder`) reservaba 544 bytes, y el constructor de los 4 buffers de vibración escribía hasta 16 bytes más allá. Las dos librerías veían con tamaños distintos un componente de ROS (`realtime_tools`) que forma parte de esos buffers. Con un solo buffer la diferencia entraba en el margen que deja el sistema al reservar memoria; con 4 buffers se salía. Por eso la falla empezó con el cambio de vibración y era intermitente: según qué hubiera en la memoria pisada, se caía una mano, la otra o ninguna. **Corrección:** los buffers de vibración se movieron a una estructura interna que solo conoce la librería del driver, de modo que el tamaño del objeto ya no depende de cómo cada paquete ve `realtime_tools`. Después de compilar de cero, el driver arrancó correctamente |
| 12 | Teleoperación con SG-031: **el guante vibra al tocar objetos**, pero la vibración se siente pulsante | Un registro nuevo de la teleoperación (`[SG touch ...]`) confirmó que el tacto llega bien (16 a 19 mensajes por segundo por mano) y que los niveles suben al agarrar. El pulso se debe a que cada comando reinicia la onda del motor, 10 veces por segundo. Perfil **SG-032**: vibración sostenida. La onda dura 0,5 s y se reenvía solo si el nivel cambia o cada 0,4 s; al soltar se corta enseguida |
| 13 | Con SG-032 se sigue notando el pulso | Pruebas directas sobre un motor: una sola onda de 1 s ya sube y baja de intensidad, y una onda infinita con sustain largo también pulsa. En cambio, **una onda infinita con el sustain mínimo (0,01 s) se siente continua**, y una onda mínima casi silenciosa la corta. El nodo de vibración del guante tiene ahora un **modo continuo**: arranca una onda infinita al tocar, la actualiza solo si el nivel cambia 10 o más (y cada 0,5 s por seguridad), la corta al soltar, y apaga todo si deja de recibir comandos durante 0,5 s. Perfil **SG-033** |
| 14 | Con SG-033 **la vibración es continua**. Al soltar el objeto tarda en cortarse | El corte en el guante es inmediato. La demora viene del tacto: la Inspire tarda entre 0,5 y 0,7 s en abrir los dedos, y la presión baja de a poco mientras se separan. Perfil **SG-034**: zona muerta 300, para que la vibración se corte apenas la presión empieza a bajar. Los agarres firmes (500 a 2500) se siguen sintiendo; se pierden los toques muy suaves |

Durante la sesión del 4 de diciembre hubo además un fallo de arranque del driver del guante: los controladores no levantaban. Se resolvió limpiando los procesos que habían quedado de un lanzamiento anterior.

---

## 5. Perfiles disponibles

| Perfil | Base | Descripción |
|---|---|---|
| SG-000 | — | Configuración base |
| SG-001 – SG-006 | SG-000 | Variantes iniciales de frenos y pulgar |
| SG-007 | SG-000 | Sin vibración |
| SG-008 | SG-000 | Tacto más sensible |
| SG-009 / SG-010 | SG-000 | Fuerza máxima de la Inspire 500 / 1500 |
| SG-011 | SG-000 | Velocidad de la Inspire 500 |
| SG-012 / SG-013 | SG-000 | Más cierre del pulgar |
| SG-014 | SG-000 | Procesamiento a 60 Hz |
| SG-015 | SG-014 | 60 Hz + Inspire a velocidad máxima |
| SG-016 | SG-000 | Cierre del pulgar con articulaciones distales |
| SG-017 | SG-016 | SG-016 + 60 Hz + velocidad máxima (**latencia aceptada**) |
| SG-018 | SG-017 | Frenos solo con fuerza de cierre |
| SG-019 | SG-018 | Frenos solo con el dedo trabado |
| SG-020 | SG-019 | Igual que SG-019, más estricto |
| SG-021 | SG-019 | Freno al 100 % con el dedo trabado (**frenos aprobados**) |
| SG-022 | SG-019 | Freno mínimo 60 %, crece con la fuerza |
| SG-023 / SG-024 | SG-021 | Tacto más sensible / muy sensible |
| SG-025 | SG-021 | Palma al 30 % |
| SG-026 | SG-025 | Palma al 30 % + tacto sensible |
| SG-027 | SG-021 | Palma al 15 % + tacto sensible |
| SG-028 | SG-026 | Palma callada mientras vibran las puntas |
| SG-029 | SG-028 | Tacto de todo el dedo + reposo restado |
| SG-030 | SG-029 | Zona muerta 150 para la presión residual |
| SG-031 | SG-030 | Comandos de vibración a 10 Hz con pulsos de 0,15 s (primera vibración en teleoperación, pulsante) |
| SG-032 | SG-031 | Vibración sostenida con ondas de 0,5 s (todavía pulsante) |
| SG-033 | SG-031 | Vibración continua con onda infinita en el guante (**vibración continua lograda**) |
| SG-034 | SG-033 | Zona muerta 300 para cortar antes al soltar (**en prueba**) |

**Perfil de trabajo actual:** SG-034. Incluye el pulgar de SG-016, la latencia de SG-017 y los frenos de SG-021.

---

## 6. Herramientas de diagnóstico

Se agregaron estas herramientas para las pruebas:

- **Monitor de estado de la Inspire** (`teleop/utils/inspire_state_monitor.py`): muestra por motor el ángulo pedido y el real, la fuerza, la corriente, la temperatura, el estado y los errores.
- **Monitor de tacto de la Inspire** (`teleop/utils/inspire_touch_monitor.py`): muestra la presión de cada zona de tacto (extremo, yema, falange y palma) por mano.
- **Registros de la teleoperación**, dos veces por segundo:
  - `[SG brakes ...]`: fuerza de cada dedo, si está trabado (`*`) y el nivel de freno enviado.
  - `[SG vib ...]`: nivel de vibración enviado a cada motor.
  - `[SG touch ...]` (cada 2 s): mensajes de tacto por segundo, valor máximo y reposo de cada zona, y nivel final de cada canal.

Mediciones relevantes de la Inspire:
- sigue los comandos con un error de ±15 unidades (sobre 1000);
- no hubo cortes por fuerza con los umbrales de fábrica;
- la temperatura se mantuvo estable entre 40 y 46 °C.

---

## 7. Pendientes para la próxima sesión

1. **Vibración:** probar SG-034 y confirmar que se corta más rápido al soltar sin perder los agarres. Después, ajustar la sensibilidad con los valores medidos en el agarre de la botella.
2. **Driver del guante:** confirmar en varios arranques seguidos que la corrección de memoria eliminó la caída intermitente.
3. **Mano izquierda:** durante la sesión no se registró vibración en el lado izquierdo; verificar que la Inspire izquierda publique datos de tacto.
4. **Palma:** decidir si la palma se calla por completo mientras vibran las puntas (SG-028 en adelante) o si queda de fondo con baja intensidad.
5. **Fuerzas por dedo:** registrar con el monitor las fuerzas de índice, medio y anular en agarres reales, para afinar umbrales.
6. **Perfil final:** consolidar en un único perfil recomendado los ajustes aprobados de pulgar, latencia, frenos y vibración.

---

## 8. Notas operativas

- **Guantes en uso:** izquierdo `00799` y derecho `00768`. El archivo `gloves.yaml` de esa máquina tiene esos números de serie, distintos de los del repositorio (`00801` y `00804`).
- **Código del guante:** la máquina del guante debe tener compilada la rama `FranRFH/different_config` de `senseglove_ros`, que incluye el nodo de vibración y los cambios del driver.
- **Compilar siempre completo:** después de actualizar `senseglove_ros`, compilar con `colcon build --symlink-install --packages-up-to senseglove_bringup`. No mezclar compilaciones con y sin `--symlink-install`: si colcon da el error `existing path cannot be removed: Is a directory`, borrar `build`, `install` y `log` y compilar de cero.
- **Reinicio del driver del guante:** si los controladores no levantan (el log muestra `Failed to acquire lock`, `waiting for service .../controller_manager` o `Esperando el servicio .../haptics_controller/get_parameters`):
  1. cerrar todos los procesos del lanzamiento anterior antes de volver a lanzar;
  2. si eso no alcanza, reiniciar el contenedor con `docker restart docker-senseglove_ros-1` y relanzar. Esto resolvió el problema el 10 de diciembre.
- **Arranque con SG-029:** durante los primeros segundos, las manos Inspire no deben tocar nada, porque en ese momento se mide el valor de reposo del tacto.
