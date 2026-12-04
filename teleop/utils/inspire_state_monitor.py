"""
Live monitor of the Inspire FTP/DFTP hands: commanded vs reached angle,
force, status and errors per motor.

Run it next to the teleop to see why a finger stops before its target:
    python utils/inspire_state_monitor.py --network-interface enp3s0
    python utils/inspire_state_monitor.py --motors thumb_bend thumb_rot
"""

import argparse
import threading
import time

from inspire_sdkpy import inspire_dds
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber

MOTORS = ['pinky', 'ring', 'middle', 'index', 'thumb_bend', 'thumb_rot']

STATUS = {
    0: 'abriendo',
    1: 'cerrando',
    2: 'llegó a posición',
    3: 'PARÓ POR FUERZA',
    5: 'PARÓ POR CORRIENTE',
    6: 'TRABADO',
    7: 'FALLA',
    255: 'ERROR',
}

ERRORS = {0: 'trabado', 1: 'sobretemperatura', 2: 'sobrecorriente', 3: 'motor', 4: 'comunicación'}


def describe_err(value):
    names = [name for bit, name in ERRORS.items() if value & (1 << bit)]
    return ','.join(names) if names else '-'


class Side:
    def __init__(self, side):
        self.side = side
        self.lock = threading.Lock()
        self.ctrl = None
        self.state = None
        self.ctrl_sub = ChannelSubscriber(f'rt/inspire_hand/ctrl/{side}', inspire_dds.inspire_hand_ctrl)
        self.ctrl_sub.Init(self._on_ctrl, 10)
        self.state_sub = ChannelSubscriber(f'rt/inspire_hand/state/{side}', inspire_dds.inspire_hand_state)
        self.state_sub.Init(self._on_state, 10)

    def _on_ctrl(self, msg):
        # Only angle commands carry a target; settings-only messages are skipped
        if msg.mode & 0b0001:
            with self.lock:
                self.ctrl = msg

    def _on_state(self, msg):
        with self.lock:
            self.state = msg

    def rows(self, motor_idx):
        with self.lock:
            ctrl, state = self.ctrl, self.state
        if state is None:
            return [f'  {self.side}: sin estado (¿driver de la mano corriendo? ¿interfaz correcta?)']
        out = []
        for i in motor_idx:
            target = ctrl.angle_set[i] if ctrl is not None else None
            reached = state.angle_act[i]
            gap = '' if target is None else f'{reached - target:+5d}'
            out.append(
                f'  {self.side} {MOTORS[i]:<10} pedido={target if target is not None else "--":>4} '
                f'real={reached:>4} dif={gap:>5}  fuerza={state.force_act[i]:>5}  '
                f'corriente={state.current[i]:>4}  temp={state.temperature[i]:>3}C  '
                f'estado={STATUS.get(state.status[i], state.status[i])}  err={describe_err(state.err[i])}')
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--network-interface', default=None, help='DDS interface towards the robot, e.g. enp3s0')
    parser.add_argument('--motors', nargs='+', default=['thumb_bend', 'thumb_rot'], choices=MOTORS)
    parser.add_argument('--sides', nargs='+', default=['l', 'r'], choices=['l', 'r'])
    parser.add_argument('--rate', type=float, default=4.0, help='Prints per second')
    args = parser.parse_args()

    if args.network_interface:
        ChannelFactoryInitialize(0, args.network_interface)
    else:
        ChannelFactoryInitialize(0)

    sides = [Side(s) for s in args.sides]
    motor_idx = [MOTORS.index(m) for m in args.motors]
    print('angle 0 = cerrado, 1000 = abierto. Ctrl+C para salir.')
    try:
        while True:
            print(time.strftime('%H:%M:%S'))
            for side in sides:
                print('\n'.join(side.rows(motor_idx)))
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
