"""Sixty-digit hand differentials of the predeclared quotient and coax fit."""
from dataclasses import dataclass
from decimal import Decimal, localcontext


@dataclass(frozen=True)
class Z:
    """A Decimal complex pair; every operation stays in the active context."""
    r: Decimal
    i: Decimal = Decimal(0)

    @staticmethod
    def of(x):
        if isinstance(x, Z):
            return x
        if isinstance(x, complex):
            return Z(Decimal(str(x.real)), Decimal(str(x.imag)))
        return Z(Decimal(str(x)))

    def __add__(self, other):
        b = Z.of(other)
        return Z(self.r+b.r, self.i+b.i)

    __radd__ = __add__

    def __neg__(self):
        return Z(-self.r, -self.i)

    def __sub__(self, other):
        return self + -Z.of(other)

    def __rsub__(self, other):
        return Z.of(other) + -self

    def __mul__(self, other):
        b = Z.of(other)
        return Z(self.r*b.r-self.i*b.i, self.r*b.i+self.i*b.r)

    __rmul__ = __mul__

    def conj(self):
        return Z(self.r, -self.i)

    def __truediv__(self, other):
        b = Z.of(other)
        numerator = self*b.conj()
        den = b.r*b.r+b.i*b.i
        return Z(numerator.r/den, numerator.i/den)

    def __rtruediv__(self, other):
        return Z.of(other)/self

    def value(self):
        return complex(float(self.r), float(self.i))


V = ((1+.25j, .25+.125j), (.125-.25j, 1.5-.25j))
J = ((.5-.125j, -.125+.0625j), (-.0625-.125j, .75+.125j))
W = ((1, 2), (3, 4))


def wire_lumped_oracle():
    """Differentiate each quotient by each real V/I leaf, in drive/receive order."""
    with localcontext() as ctx:
        ctx.prec = 60
        v = [[Z.of(x) for x in row] for row in V]
        j = [[Z.of(x) for x in row] for row in J]
        result = []
        for channel in (0, 1):
            gradients = []
            for drive in range(2):
                row = []
                for receive in range(2):
                    components = []
                    for seed in (1, 1j):
                        d = Z.of(seed)*(64 if channel else 1)
                        coefficient = Z.of(0)
                        for out in range(2):
                            den = v[drive][drive]+j[drive][drive]
                            num = v[drive][out]-j[drive][out]
                            dn = d*(1 if channel == 0 else -1) if out == receive else Z.of(0)
                            dd = d if receive == drive else Z.of(0)
                            ds = (dn*den-num*dd)/(den*den)
                            coefficient += W[out][drive]*ds
                        components.append(float(coefficient.r+coefficient.i))
                    row.append(components)
                gradients.append(row)
            result.append(gradients)
        return result


def coax_oracle():
    """Differentiate the active conjugated acosh branch and full least squares.

    Phi, its Gram inverse and beta have exact values at the declared case.
    dPhi^H times the nonzero fit residual is retained in db-dM*beta.
    """
    with localcontext() as ctx:
        ctx.prec = 60
        t = [Z.of(x) for x in (-11.5j, 17, -14j)]
        phi = [[Z.of(x) for x in row] for row in ((-.5j, 2j), (1, 1), (2j, -.5j))]
        den = Z.of(289)
        numerator = (t[0]+t[2])*t[1].conj()
        inv = [[Z.of(21)/4, Z.of(1)], [Z.of(1), Z.of(21)/4]]
        det = Z.of(425)/16
        grads = []
        for plane in range(3):
            row = []
            for seed in (1, 1j):
                dt = [Z.of(seed if k == plane else 0) for k in range(3)]
                dn = (dt[0]+dt[2])*t[1].conj()+(t[0]+t[2])*dt[1].conj()
                dd = 2*(t[1].conj()*dt[1]).r
                dp = (den*dn-numerator*dd)/(den*den)
                theta = (Z.of(1j)*2*dp/5).conj()
                dphi = [[phi[k][col]*(-1, 0, 1)[k]*(1 if col == 0 else -1)*theta
                         for col in range(2)] for k in range(3)]
                db = [sum(dphi[k][col].conj()*t[k]+phi[k][col].conj()*dt[k]
                          for k in range(3)) for col in range(2)]
                dm0 = [sum(dphi[k][col].conj()*phi[k][0]+phi[k][col].conj()*dphi[k][0]
                           for k in range(3)) for col in range(2)]
                rhs = [db[col]+dm0[col] for col in range(2)]
                d_beta_b = sum(inv[1][col]*rhs[col] for col in range(2))/det
                ds = d_beta_b*96/25
                row.append(ds.r+ds.i)
            grads.append(row)
        assert abs(grads[1][0]-Decimal(332544)/180625) < Decimal('1e-55')
        assert abs(grads[1][1]-Decimal(339456)/180625) < Decimal('1e-55')
        return [[float(x) for x in row] for row in grads]


def reference_plane_oracle():
    """B times O inverse, evaluated without the production decomposer."""
    with localcontext() as ctx:
        ctx.prec = 60
        o = [[Z.of(1), Z.of(1)/8], [Z.of(1)/4, Z.of(1)]]
        b = [[Z.of(1)/4, Z.of(1)/8], [Z.of(1)/8, Z.of(1)/4]]
        det = o[0][0]*o[1][1]-o[0][1]*o[1][0]
        inv = [[o[1][1]/det, -o[0][1]/det], [-o[1][0]/det, o[0][0]/det]]
        return [[sum(b[r][k]*inv[k][c] for k in range(2)).value()
                 for c in range(2)] for r in range(2)]
