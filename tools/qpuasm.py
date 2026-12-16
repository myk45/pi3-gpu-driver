#!/usr/bin/env python3
"""QPU assembler for the VideoCore IV (V3D 2.1).

Written from the encoding tables in the VideoCore IV 3D Architecture
Reference Guide, Section 3. Emits a C header with one uint64_t array per
source file.

Syntax, one instruction per line:

    <add op> ; <mul op> [; <signal>]
    ldi <dst>[, <dst2>], <imm>
    bra|brr [<cond>,] <label>       (3 delay slots follow every branch)
    sacq <n> / srel <n>             (semaphore acquire / release)
    label:

Either ALU slot may be omitted or written `nop`. A lone op goes to whichever
unit has that opcode (`mov` defaults to the add unit). Ops take suffixes:
    .sf                 set flags
    .ifz .ifnz .ifn .ifnn .ifc .ifnc .never   condition
    .pack8888 .pack8a .pack8b .pack8c .pack8d mul-unit float->8-bit colour pack
Destination suffixes for regfile A writes: ra3.16a ra3.16b ra3.8a .. ra3.8888
Source suffixes for regfile A unpack:      ra3.16a ra3.16b ra3.8a .. ra3.8dr
Signals: bkpt thrsw thrend sbwait sbdone lthrsw loadcv loadc ldcend ldtmu0
         ldtmu1 loadam
Comments start with # or //. Integers, hex and floats are accepted as
immediates; small immediates (-16..15, 2^-8..2^7 floats) are used for ALU
operands automatically.
"""
import re
import struct
import sys

ADD_OPS = {
    'nop': 0, 'fadd': 1, 'fsub': 2, 'fmin': 3, 'fmax': 4, 'fminabs': 5,
    'fmaxabs': 6, 'ftoi': 7, 'itof': 8, 'add': 12, 'sub': 13, 'shr': 14,
    'asr': 15, 'ror': 16, 'shl': 17, 'min': 18, 'max': 19, 'and': 20,
    'or': 21, 'xor': 22, 'not': 23, 'clz': 24, 'v8adds': 30, 'v8subs': 31,
}
MUL_OPS = {
    'nop': 0, 'fmul': 1, 'mul24': 2, 'v8muld': 3, 'v8min': 4, 'v8max': 5,
    'v8adds_m': 6, 'v8subs_m': 7,
}
UNARY = {'ftoi', 'itof', 'not', 'clz', 'mov'}
CONDS = {'never': 0, 'always': 1, 'ifz': 2, 'ifnz': 3, 'ifn': 4, 'ifnn': 5,
         'ifc': 6, 'ifnc': 7}
SIGNALS = {'bkpt': 0, 'nosig': 1, 'thrsw': 2, 'thrend': 3, 'sbwait': 4,
           'sbdone': 5, 'lthrsw': 6, 'loadcv': 7, 'loadc': 8, 'ldcend': 9,
           'ldtmu0': 10, 'ldtmu1': 11, 'loadam': 12}
BRANCH_CONDS = {'allz': 0, 'allnz': 1, 'anyz': 2, 'anynz': 3, 'alln': 4,
                'allnn': 5, 'anyn': 6, 'anynn': 7, 'allc': 8, 'allnc': 9,
                'anyc': 10, 'anync': 11, 'always': 15}
MUL_PACK = {'pack8888': 3, 'pack8a': 4, 'pack8b': 5, 'pack8c': 6, 'pack8d': 7}
RA_PACK = {'16a': 1, '16b': 2, '8888': 3, '8a': 4, '8b': 5, '8c': 6, '8d': 7,
           '16as': 9, '16bs': 10, '8888s': 11, '8as': 12, '8bs': 13,
           '8cs': 14, '8ds': 15}
RA_UNPACK = {'16a': 1, '16b': 2, '8dr': 3, '8a': 4, '8b': 5, '8c': 6, '8d': 7}

# Read sources: name -> list of (file, addr). file 'A'/'B'.
READ_REGS = {
    'unif': [('A', 32), ('B', 32)],
    'vary': [('A', 35), ('B', 35)],
    'elem_num': [('A', 38)],
    'qpu_num': [('B', 38)],
    'x_coord': [('A', 41)],
    'y_coord': [('B', 41)],
    'ms_flags': [('A', 42)],
    'rev_flag': [('B', 42)],
    'vpm': [('A', 48), ('B', 48)],
    'vr_busy': [('A', 49)],
    'vw_busy': [('B', 49)],
    'vr_wait': [('A', 50)],
    'vw_wait': [('B', 50)],
    'mutex': [('A', 51), ('B', 51)],
}
# Write destinations: name -> (file or None for either, addr)
WRITE_REGS = {
    'r0': (None, 32), 'r1': (None, 33), 'r2': (None, 34), 'r3': (None, 35),
    'tmu_noswap': (None, 36), 'r5quad': ('A', 37), 'r5rep': ('B', 37),
    'host_int': (None, 38), 'nop': (None, 39), '-': (None, 39),
    'unif_addr': (None, 40), 'quad_x': ('A', 41), 'quad_y': ('B', 41),
    'ms_flags': ('A', 42), 'rev_flag': ('B', 42),
    'tlb_stencil': (None, 43), 'tlb_z': (None, 44), 'tlb_c_ms': (None, 45),
    'tlb_c': (None, 46), 'tlb_am': (None, 47), 'vpm': (None, 48),
    'vr_setup': ('A', 49), 'vw_setup': ('B', 49),
    'vr_addr': ('A', 50), 'vw_addr': ('B', 50),
    'mutex_release': (None, 51), 'sfu_recip': (None, 52),
    'sfu_rsqrt': (None, 53), 'sfu_exp': (None, 54), 'sfu_log': (None, 55),
    'tmu0_s': (None, 56), 'tmu0_t': (None, 57), 'tmu0_r': (None, 58),
    'tmu0_b': (None, 59), 'tmu1_s': (None, 60), 'tmu1_t': (None, 61),
    'tmu1_r': (None, 62), 'tmu1_b': (None, 63),
}
ACC_MUX = {'r0': 0, 'r1': 1, 'r2': 2, 'r3': 3, 'r4': 4, 'r5': 5}
NOP_ADDR = 39


class AsmError(Exception):
    pass


def small_imm(value):
    """Return the 6-bit small immediate encoding for value, or None."""
    if isinstance(value, int):
        if 0 <= value <= 15:
            return value
        if -16 <= value <= -1:
            return value + 32
        return None
    for i in range(8):            # 32..39 : 1.0 .. 128.0
        if value == float(1 << i):
            return 32 + i
    for i in range(8):            # 40..47 : 1/256 .. 1/2
        if value == 1.0 / (1 << (8 - i)):
            return 40 + i
    return None


def parse_number(tok):
    tok = tok.strip()
    try:
        if re.fullmatch(r'[-+]?0x[0-9a-fA-F]+', tok):
            return int(tok, 16)
        if re.fullmatch(r'[-+]?\d+', tok):
            return int(tok)
        if re.fullmatch(r'[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?f?', tok):
            return float(tok.rstrip('f'))
    except ValueError:
        pass
    return None


def imm32(value):
    if isinstance(value, float):
        return struct.unpack('<I', struct.pack('<f', value))[0]
    return value & 0xffffffff


class Inst:
    """Accumulates the fields of one ALU instruction."""

    def __init__(self):
        self.sig = 1
        self.unpack = 0
        self.pm = 0
        self.pack = 0
        self.cond_add = 0
        self.cond_mul = 0
        self.sf = 0
        self.ws = None
        self.waddr_add = NOP_ADDR
        self.waddr_mul = NOP_ADDR
        self.op_add = 0
        self.op_mul = 0
        self.raddr_a = None
        self.raddr_b = None
        self.small = None
        self.mux = {'add_a': 0, 'add_b': 0, 'mul_a': 0, 'mul_b': 0}
        self.add_dst_file = None
        self.mul_dst_file = None
        self.pending = []     # (operand, port) reads, resolved together

    def resolve_reads(self):
        """Assign read ports: fixed-file operands first, then flexible ones
        (unif, vary, vpm, mutex) take whichever file is still free."""
        def flexible(op):
            name = op.partition('.')[0]
            return name in READ_REGS and len(READ_REGS[name]) > 1
        for operand, port in sorted(self.pending, key=lambda p: flexible(p[0])):
            self.read(operand, port)
        self.pending = []

    def use_raddr(self, file, addr):
        attr = 'raddr_a' if file == 'A' else 'raddr_b'
        cur = getattr(self, attr)
        if cur is None or cur == addr:
            if file == 'B' and self.small is not None:
                return False
            setattr(self, attr, addr)
            return True
        return False

    def read(self, operand, port):
        """Resolve a source operand and set the input mux for `port`."""
        name, _, suffix = operand.partition('.')
        if name in ACC_MUX:
            if suffix:
                if name != 'r4' or suffix not in RA_UNPACK:
                    raise AsmError(f'bad unpack on {operand}')
                self.set_unpack(RA_UNPACK[suffix], pm=1)
            self.mux[port] = ACC_MUX[name]
            return
        m = re.fullmatch(r'r([ab])(\d+)', name)
        if m:
            file, addr = m.group(1).upper(), int(m.group(2))
            if addr > 31:
                raise AsmError(f'bad register {operand}')
            if suffix:
                if file != 'A' or suffix not in RA_UNPACK:
                    raise AsmError(f'unpack only on regfile A: {operand}')
                self.set_unpack(RA_UNPACK[suffix], pm=0)
            if not self.use_raddr(file, addr):
                raise AsmError(f'regfile {file} read port conflict at {operand}')
            self.mux[port] = 6 if file == 'A' else 7
            return
        if name in READ_REGS:
            for file, addr in READ_REGS[name]:
                if self.use_raddr(file, addr):
                    self.mux[port] = 6 if file == 'A' else 7
                    return
            raise AsmError(f'no free read port for {operand}')
        value = parse_number(operand)
        if value is not None:
            enc = small_imm(value)
            if enc is None:
                raise AsmError(f'{operand} is not a small immediate (use ldi)')
            if self.raddr_b is not None or (self.small is not None and self.small != enc):
                raise AsmError(f'small immediate {operand} conflicts with regfile B read')
            self.small = enc
            self.sig = 13
            self.mux[port] = 7
            return
        raise AsmError(f'unknown source operand {operand}')

    def set_unpack(self, value, pm):
        if self.unpack not in (0, value) or (self.unpack and self.pm != pm):
            raise AsmError('conflicting unpack modes')
        self.unpack = value
        if value:
            self.pm = pm

    def write(self, dest, unit):
        """Resolve a destination; returns (addr, required file or None)."""
        name, _, suffix = dest.partition('.')
        m = re.fullmatch(r'r([ab])(\d+)', name)
        if m:
            file, addr = m.group(1).upper(), int(m.group(2))
            if suffix:
                if file != 'A' or suffix not in RA_PACK:
                    raise AsmError(f'pack only on regfile A writes: {dest}')
                if self.pm:
                    raise AsmError('regfile A pack conflicts with pm=1 mode')
                self.pack = RA_PACK[suffix]
            return addr, file
        if name in WRITE_REGS:
            if suffix:
                raise AsmError(f'no pack on {dest}')
            return WRITE_REGS[name][1], WRITE_REGS[name][0]
        raise AsmError(f'unknown destination {dest}')

    def resolve_ws(self):
        # ws=0: add -> A, mul -> B.  ws=1: add -> B, mul -> A.
        need = set()
        if self.add_dst_file:
            need.add(0 if self.add_dst_file == 'A' else 1)
        if self.mul_dst_file:
            need.add(0 if self.mul_dst_file == 'B' else 1)
        if len(need) > 1:
            raise AsmError('add and mul destinations need conflicting write swap')
        self.ws = need.pop() if need else 0

    def encode(self):
        self.resolve_ws()
        ra = NOP_ADDR if self.raddr_a is None else self.raddr_a
        rb = self.small if self.small is not None else (
            NOP_ADDR if self.raddr_b is None else self.raddr_b)
        hi = (self.sig << 28 | self.unpack << 25 | self.pm << 24 |
              self.pack << 20 | self.cond_add << 17 | self.cond_mul << 14 |
              self.sf << 13 | self.ws << 12 | self.waddr_add << 6 |
              self.waddr_mul)
        lo = (self.op_mul << 29 | self.op_add << 24 | ra << 18 | rb << 12 |
              self.mux['add_a'] << 9 | self.mux['add_b'] << 6 |
              self.mux['mul_a'] << 3 | self.mux['mul_b'])
        return hi << 32 | lo


def split_operands(text):
    return [t.strip() for t in text.split(',')] if text.strip() else []


def parse_op(text):
    """'fadd.sf.ifz r0, r1, r2' -> ('fadd', {'sf','ifz'}, ['r0','r1','r2'])"""
    text = text.strip()
    m = re.match(r'([\w.]+)\s*(.*)', text)
    if not m:
        raise AsmError(f'cannot parse "{text}"')
    head, rest = m.group(1), m.group(2)
    parts = head.split('.')
    return parts[0].lower(), set(p.lower() for p in parts[1:]), split_operands(rest)


def apply_alu(inst, text, unit):
    op, mods, args = parse_op(text)
    if op == 'nop' and not args:
        return
    table = ADD_OPS if unit == 'add' else MUL_OPS
    if op == 'mov':
        opcode = ADD_OPS['or'] if unit == 'add' else MUL_OPS['v8min']
    else:
        key = op if unit == 'add' or op not in ('v8adds', 'v8subs') else op + '_m'
        if key not in table:
            raise AsmError(f'{op} is not a {unit}-unit op')
        opcode = table[key]
    if op in UNARY:
        if len(args) != 2:
            raise AsmError(f'{op} takes dst, src')
        args = [args[0], args[1], args[1]]
    if len(args) != 3:
        raise AsmError(f'{op} takes dst, a, b')
    cond = 1
    for mod in mods:
        if mod == 'sf':
            inst.sf = 1
        elif mod in CONDS:
            cond = CONDS[mod]
        elif mod in MUL_PACK:
            if unit != 'mul':
                raise AsmError('colour pack only on the mul unit')
            if inst.pack and not inst.pm:
                raise AsmError('colour pack conflicts with regfile A pack')
            inst.pm, inst.pack = 1, MUL_PACK[mod]
        else:
            raise AsmError(f'unknown modifier .{mod}')
    addr, file = inst.write(args[0], unit)
    inst.pending.append((args[1], f'{unit}_a'))
    inst.pending.append((args[2], f'{unit}_b'))
    if unit == 'add':
        inst.op_add, inst.cond_add, inst.waddr_add, inst.add_dst_file = opcode, cond, addr, file
    else:
        inst.op_mul, inst.cond_mul, inst.waddr_mul, inst.mul_dst_file = opcode, cond, addr, file


def unit_for(text):
    op = parse_op(text)[0]
    if op in ('mov', 'nop'):
        return 'add'
    if op in ADD_OPS:
        return 'add'
    if op in MUL_OPS:
        return 'mul'
    raise AsmError(f'unknown op {op}')


class Assembler:
    def __init__(self):
        self.code = []        # list of (kind, payload, lineno)
        self.labels = {}

    def assemble_line(self, line, lineno):
        line = re.split(r'#|//', line, maxsplit=1)[0].strip()
        if not line:
            return
        while True:
            m = re.match(r'(\w+):\s*(.*)', line)
            if not m:
                break
            self.labels[m.group(1)] = len(self.code)
            line = m.group(2).strip()
        if not line:
            return
        self.code.append((line, lineno))

    def encode_line(self, line, index):
        word = line.split()[0].lower().split('.')[0]
        if word == 'ldi':
            return self.encode_ldi(line)
        if word in ('bra', 'brr'):
            return self.encode_branch(line, index)
        if word in ('sacq', 'srel'):
            n = int(line.split()[1])
            hi = 0xE << 28 | 4 << 25 | NOP_ADDR << 6 | NOP_ADDR
            lo = (1 << 4 if word == 'sacq' else 0) | (n & 15)
            return hi << 32 | lo
        inst = Inst()
        parts = [p.strip() for p in line.split(';')]
        alu = []
        for p in parts:
            if p.lower() in SIGNALS:
                if inst.sig not in (1,):
                    raise AsmError('more than one signal')
                inst.sig = SIGNALS[p.lower()]
            else:
                alu.append(p)
        if len(alu) > 2:
            raise AsmError('too many ops')
        if len(alu) == 2:
            apply_alu(inst, alu[0], 'add')
            apply_alu(inst, alu[1], 'mul')
        elif len(alu) == 1:
            apply_alu(inst, alu[0], unit_for(alu[0]))
        inst.resolve_reads()
        if inst.small is not None and inst.sig != 13:
            raise AsmError('a signal cannot be combined with a small immediate')
        return inst.encode()

    def encode_ldi(self, line):
        op, mods, args = parse_op(line)
        if len(args) not in (2, 3):
            raise AsmError('ldi dst[, dst2], imm')
        value = parse_number(args[-1])
        if value is None:
            raise AsmError(f'bad immediate {args[-1]}')
        inst = Inst()
        cond = 1
        for mod in mods:
            if mod == 'sf':
                inst.sf = 1
            elif mod in CONDS:
                cond = CONDS[mod]
            else:
                raise AsmError(f'unknown modifier .{mod}')
        addr, file = inst.write(args[0], 'add')
        inst.waddr_add, inst.add_dst_file, inst.cond_add = addr, file, cond
        if len(args) == 3:
            addr, file = inst.write(args[1], 'mul')
            inst.waddr_mul, inst.mul_dst_file, inst.cond_mul = addr, file, cond
        inst.resolve_ws()
        hi = (0xE << 28 | inst.pm << 24 | inst.pack << 20 |
              inst.cond_add << 17 | inst.cond_mul << 14 | inst.sf << 13 |
              inst.ws << 12 | inst.waddr_add << 6 | inst.waddr_mul)
        return hi << 32 | imm32(value)

    def encode_branch(self, line, index):
        op, _, args = parse_op(line)
        cond = 15
        if len(args) == 2:
            cond = BRANCH_CONDS[args[0].lower()]
            target = args[1]
        elif len(args) == 1:
            target = args[0]
        else:
            raise AsmError('bra/brr [cond,] label')
        if target not in self.labels:
            raise AsmError(f'unknown label {target}')
        if op == 'brr':
            imm = (self.labels[target] - (index + 4)) * 8
            rel = 1
        else:
            raise AsmError('absolute branches are not supported; use brr')
        hi = (0xF << 28 | cond << 20 | rel << 19 | NOP_ADDR << 6 | NOP_ADDR)
        return hi << 32 | (imm & 0xffffffff)

    def assemble(self, text, name='<src>'):
        for lineno, line in enumerate(text.splitlines(), 1):
            self.assemble_line(line, lineno)
        out = []
        for index, (line, lineno) in enumerate(self.code):
            try:
                out.append(self.encode_line(line, index))
            except AsmError as e:
                raise AsmError(f'{name}:{lineno}: {e}\n    {line}') from None
        return check_hazards(out, self.code, name)


def _fields(w):
    hi, lo = w >> 32, w & 0xffffffff
    return {
        'sig': hi >> 28, 'ws': (hi >> 12) & 1,
        'cond_add': (hi >> 17) & 7, 'cond_mul': (hi >> 14) & 7,
        'waddr_add': (hi >> 6) & 63, 'waddr_mul': hi & 63,
        'op_mul': lo >> 29, 'op_add': (lo >> 24) & 31,
        'raddr_a': (lo >> 18) & 63, 'raddr_b': (lo >> 12) & 63,
        'add_a': (lo >> 9) & 7, 'add_b': (lo >> 6) & 7,
        'mul_a': (lo >> 3) & 7, 'mul_b': lo & 7,
    }


def _writes(f):
    """Physical regfile locations and I/O addresses written by an instruction."""
    out = set()
    if f['sig'] == 15 or f['sig'] == 14 or True:
        if f['cond_add'] or f['sig'] == 15:
            out.add(('B' if f['ws'] else 'A', f['waddr_add']))
        if f['cond_mul'] or f['sig'] == 15:
            out.add(('A' if f['ws'] else 'B', f['waddr_mul']))
    return out


def _reads(f):
    if f['sig'] in (14, 15):
        return set(), set()
    muxes = []
    if f['op_add']:
        muxes += [f['add_a'], f['add_b']]
    if f['op_mul']:
        muxes += [f['mul_a'], f['mul_b']]
    regs = set()
    if 6 in muxes and f['raddr_a'] < 32:
        regs.add(('A', f['raddr_a']))
    if 7 in muxes and f['raddr_b'] < 32 and f['sig'] != 13:
        regs.add(('B', f['raddr_b']))
    return regs, set(muxes)


def check_hazards(words, code, name):
    """Errors for the pipeline rules in the guide's 'Summary of Instruction
    Restrictions' that are easy to break by hand."""
    for i, w in enumerate(words):
        f = _fields(w)
        regs, muxes = _reads(f)
        line, lineno = code[i]
        if i >= 1:
            pw = _writes(_fields(words[i - 1]))
            hit = {r for r in regs if r in pw}
            if hit:
                raise AsmError(f'{name}:{lineno}: reads {sorted(hit)} written by the '
                               f'previous instruction\n    {line}')
        for back in (1, 2):
            if i >= back:
                pw = _writes(_fields(words[i - back]))
                if any(a in (52, 53, 54, 55) for _, a in pw) and 4 in muxes:
                    raise AsmError(f'{name}:{lineno}: reads r4 within 2 instructions '
                                   f'of an SFU write\n    {line}')
    return words


def assemble_text(text, name='<src>'):
    return Assembler().assemble(text, name)


def main(argv):
    if len(argv) == 4 and argv[1] == '--bin':
        words = assemble_text(open(argv[3]).read(), argv[3])
        open(argv[2], 'wb').write(b''.join(w.to_bytes(8, 'little') for w in words))
        return 0
    if len(argv) < 3 or argv[1] != '-o':
        print('usage: qpuasm.py -o out.h file.qasm... | --bin out.bin file.qasm', file=sys.stderr)
        return 2
    out_path, sources = argv[2], argv[3:]
    lines = ['/* Generated by tools/qpuasm.py -- do not edit. */',
             '#pragma once', '#include <stdint.h>', '']
    for path in sources:
        name = re.sub(r'\W', '_', path.rsplit('/', 1)[-1].rsplit('.', 1)[0])
        try:
            words = assemble_text(open(path).read(), path)
        except AsmError as e:
            print(f'error: {e}', file=sys.stderr)
            return 1
        lines.append(f'static const uint64_t qpu_{name}[{len(words)}] '
                     '__attribute__((aligned(8))) = {')
        for w in words:
            lines.append(f'    0x{w:016x}ull,')
        lines.append('};')
        lines.append('')
    open(out_path, 'w').write('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
