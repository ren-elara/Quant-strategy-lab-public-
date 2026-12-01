Let C,H,L,V denote close, high, low, volume; TP=(H+L+C)/3.
Every window ends at the current completed bar unless explicitly shifted.
No backward fills or centered windows are used. Population variance uses ddof=0.

| Indicator | Formula | Default |
| --- | --- | --- |
| SMA | sum of last n values / n | n=20 |
| EMA | E[t]=α C[t]+(1−α)E[t−1], α=2/(n+1) | n=20 |
| Wilder | W[t]=C[t]/n+(1−1/n)W[t−1] | caller n |
| RSI | 100−100/(1+W(max(ΔC,0))/W(max(−ΔC,0))) | n=14 |
| True Range | max(H−L, abs(H−previous C), abs(L−previous C)) | first TR=H−L |
| ATR | Wilder(TR,n) | n=14 |
| Bollinger | SMA(C,n) ± k sqrt(mean((C−window mean)²)) | n=20, k=2 |
| Rolling Z | (C−SMA(C,n))/population std(C,n) | n=20 |
| +DM / −DM | positive ΔH or −ΔL, whichever is greater; other=0 | ties=0 |
| +DI / −DI | 100 Wilder(±DM,n)/ATR(n) | n=14 |
| DX / ADX | DX=100 abs(+DI−−DI)/(+DI+−DI); ADX=Wilder(DX,n) | n=14 |
| Donchian | max(H[t−n:t−1]), min(L[t−n:t−1]) | n=20; plugins 55 |
| Rolling VWAP | sum(TP×V,n)/sum(V,n) | n=96 bars |
| VWAP σ | sqrt(max(0,sum(TP²×V,n)/sum(V,n)−VWAP²)) | n=96 |

EMA/Wilder seed with the first available value (`adjust=False`), hide values
until n observations are available, and do not use an SMA seed. RSI=100 with
only gains; RSI=50 with neither gains nor losses. Zero variance or zero volume
produces NaN, preventing entries. VWAP's 96 bars represent 96 minutes on 1m
data and one UTC day's length on 15m data; it rolls rather than resetting daily.
All plugins use ATR(14), risk fraction 1%, and a 100% notional cap. Plugin 05
uses RSI thresholds 30/70 and z-score thresholds −2/+2 in its low-ADX regime;
ADX 20–25 produces no new entries. Existing positions keep their ATR exits.