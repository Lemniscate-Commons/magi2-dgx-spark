"""Equal-split all-to-all on the physical four-node cycle. Never connect opposite NICs."""

import torch
import torch.distributed as dist


def exchange(sends, recvs):
    ops = [dist.P2POp(dist.isend, t, peer) for peer, t in sends]
    ops += [dist.P2POp(dist.irecv, t, peer) for peer, t in recvs]
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()


def pair(r, i, j, x, y, tmp):
    if j - i != 2:
        if r in (i, j):
            peer = i + j - r
            exchange([(peer, x)], [(peer, y)])
        return
    # Opposite endpoints use different intermediates, one per direction.
    left, right = (r - 1) % 4, (r + 1) % 4
    if r in (i, j):
        exchange([(right, x)], [])
        exchange([], [(left, y)])
    else:
        exchange([], [(left, tmp)])
        exchange([(right, tmp)], [])


def all_to_all(recv, send):
    r = dist.get_rank()
    if not (len(send) == 4 and send.is_contiguous() and recv.is_contiguous()):
        raise ValueError("Ring all_to_all requires contiguous 4-peer buffers")
    l, h, d = (r - 1) % 4, (r + 1) % 4, (r + 2) % 4
    recv[r].copy_(send[r])
    # Split the diagonal message across both paths, balance bytes on every link.
    a, b = send[d].view(-1).chunk(2)
    x, y = recv[d].view(-1).chunk(2)
    t, u = torch.empty_like(a), torch.empty_like(b)
    exchange([(h, send[h]), (l, send[l]), (h, a), (l, b)], [(l, recv[l]), (h, recv[h]), (l, t), (h, u)])
    exchange([(h, t), (l, u)], [(l, x), (h, y)])


def install(parallel):
    def seq_to_head(x, *, peer: bool = False):
        if peer:
            if (
                x.ndim != 4
                or x.shape[0] != 4
                or x.shape[2:] != (20, 128)
                or not x.is_contiguous()
                or x.dtype != torch.bfloat16
            ):
                raise ValueError("Invalid peer-major seq_to_head buffer")
            recv = torch.empty_like(x)
            all_to_all(recv, x)
            return recv.view(4 * x.size(1), 20, 128)
        s, h = x.size(0), x.size(1) // 4
        send = x.reshape(s, 4, h, *x.shape[2:]).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        all_to_all(recv, send)
        return recv.reshape(4 * s, h, *x.shape[2:])

    def head_to_seq(x, *, peer: bool = False):
        s = x.size(0) // 4
        send = x.reshape(4, s, *x.shape[1:]).contiguous()
        recv = torch.empty_like(send)
        all_to_all(recv, send)
        if peer:
            if recv.shape != (4, s, 16, 128):
                raise ValueError("Invalid peer-major head_to_seq buffer")
            return recv
        return recv.transpose(0, 1).reshape(s, 4 * x.size(1), *x.shape[2:])

    parallel.seq_to_head = seq_to_head
    parallel.head_to_seq = head_to_seq
