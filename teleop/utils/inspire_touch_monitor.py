"""
Live monitor of the Inspire FTP/DFTP tactile sensors: per region, the mean
of its 5 highest taxels (what the teleop uses) and the single highest taxel.

Run it next to the teleop and touch each part of the hand to see which
region reacts:
    python utils/inspire_touch_monitor.py --network-interface enp3s0
    python utils/inspire_touch_monitor.py --sides r --fingers thumb index palm
"""

import argparse
import threading
import time

import numpy as np
from inspire_sdkpy import inspire_dds
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber

FINGERS = {
    'pinky':  ('fingerone_tip_touch', 'fingerone_top_touch', 'fingerone_palm_touch'),
    'ring':   ('fingertwo_tip_touch', 'fingertwo_top_touch', 'fingertwo_palm_touch'),
    'middle': ('fingerthree_tip_touch', 'fingerthree_top_touch', 'fingerthree_palm_touch'),
    'index':  ('fingerfour_tip_touch', 'fingerfour_top_touch', 'fingerfour_palm_touch'),
    'thumb':  ('fingerfive_tip_touch', 'fingerfive_top_touch',
               'fingerfive_middle_touch', 'fingerfive_palm_touch'),
    'palm':   ('palm_touch',),
}

REGION_LABEL = {'tip': 'extremo', 'top': 'yema', 'middle': 'medio', 'palm': 'falange'}


def region_label(field):
    if field == 'palm_touch':
        return 'palma'
    return REGION_LABEL[field.split('_')[1]]


class Side:
    def __init__(self, side):
        self.side = side
        self.lock = threading.Lock()
        self.msg = None
        self.sub = ChannelSubscriber(f'rt/inspire_hand/touch/{side}', inspire_dds.inspire_hand_touch)
        self.sub.Init(self._on_touch, 10)

    def _on_touch(self, msg):
        with self.lock:
            self.msg = msg

    def rows(self, fingers):
        with self.lock:
            msg = self.msg
        if msg is None:
            return [f'  {self.side}: sin tacto (¿driver de la mano publicando touch? ¿interfaz correcta?)']
        out = []
        for finger in fingers:
            parts = []
            for field in FINGERS[finger]:
                data = np.asarray(getattr(msg, field, []), dtype=float)
                if data.size == 0:
                    parts.append(f'{region_label(field)}=--')
                    continue
                top5 = np.mean(np.sort(data)[-5:])
                parts.append(f'{region_label(field)}={top5:5.0f} (máx {data.max():5.0f})')
            out.append(f'  {self.side} {finger:<6} ' + '  '.join(parts))
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--network-interface', default=None, help='DDS interface towards the robot, e.g. enp3s0')
    parser.add_argument('--fingers', nargs='+', default=['thumb', 'index', 'palm'], choices=list(FINGERS))
    parser.add_argument('--sides', nargs='+', default=['l', 'r'], choices=['l', 'r'])
    parser.add_argument('--rate', type=float, default=4.0, help='Prints per second')
    args = parser.parse_args()

    if args.network_interface:
        ChannelFactoryInitialize(0, args.network_interface)
    else:
        ChannelFactoryInitialize(0)

    sides = [Side(s) for s in args.sides]
    print('Valor = promedio de los 5 taxeles más altos de cada zona. Ctrl+C para salir.')
    try:
        while True:
            print(time.strftime('%H:%M:%S'))
            for side in sides:
                print('\n'.join(side.rows(args.fingers)))
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
