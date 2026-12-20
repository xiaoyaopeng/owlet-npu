"""
One-outstanding Wishbone classic crossing.

`master` sits in cd_from and is driven by the upstream master.
`slave` sits in cd_to and is the downstream slave.
A 4-phase req/ack handshake moves one beat at a time. Payload is stable
before the request toggle is observed on the far side.
"""

from migen import *
from migen.genlib.cdc import MultiReg


class WishboneCDC(Module):
    def __init__(self, master, slave, cd_from, cd_to):
        if len(master.dat_w) != len(slave.dat_w) or len(master.adr) != len(slave.adr):
            raise ValueError("WishboneCDC endpoints must match data and address width")

        req = Signal()
        req_to = Signal()
        ack = Signal()
        ack_from = Signal()
        self.specials += [
            MultiReg(req, req_to, odomain=cd_to),
            MultiReg(ack, ack_from, odomain=cd_from),
        ]

        adr = Signal(len(master.adr))
        we = Signal()
        dat_w = Signal(len(master.dat_w))
        sel = Signal(len(master.sel))
        dat_r = Signal(len(master.dat_r))
        busy = Signal()

        self.comb += [
            master.dat_r.eq(dat_r),
            master.err.eq(0),
            slave.adr.eq(adr),
            slave.we.eq(we),
            slave.dat_w.eq(dat_w),
            slave.sel.eq(sel),
            slave.cti.eq(0),
            slave.bte.eq(0),
            slave.cyc.eq(req_to & ~ack),
            slave.stb.eq(req_to & ~ack),
        ]

        sync_from = getattr(self.sync, cd_from)
        sync_to = getattr(self.sync, cd_to)

        sync_from += [
            master.ack.eq(0),
            If(~busy,
                If(master.cyc & master.stb,
                    adr.eq(master.adr),
                    we.eq(master.we),
                    dat_w.eq(master.dat_w),
                    sel.eq(master.sel),
                    req.eq(1),
                    busy.eq(1),
                )
            ).Elif(req & ack_from,
                master.ack.eq(1),
                req.eq(0),
            ).Elif(~ack_from,
                busy.eq(0),
            )
        ]

        sync_to += [
            If(~req_to,
                ack.eq(0),
            ).Elif(slave.ack,
                dat_r.eq(slave.dat_r),
                ack.eq(1),
            )
        ]
