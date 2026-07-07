"""
In ra N dia chi PHISHING THAT (isp=1) tu MulDiGraph.pkl de test eth_lookup.py cho dung.
Chay: python list_phishing_addrs.py --pkl_file "C:\\...\\MulDiGraph.pkl" --n 10
"""

import argparse
import pickle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl_file", required=True)
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    print("Dang doc MulDiGraph.pkl...")
    with open(args.pkl_file, "rb") as f:
        G = pickle.load(f)

    phishing_nodes = [n for n, d in G.nodes(data=True) if d.get("isp") in (1, True, "1")]
    print(f"Tong so phishing nodes: {len(phishing_nodes)}\n")

    print(f"{args.n} dia chi phishing THAT, sap xep theo so giao dich giam dan (de test):")
    scored = []
    for n in phishing_nodes:
        deg = G.in_degree(n) + G.out_degree(n)
        scored.append((n, deg))
    scored.sort(key=lambda x: -x[1])

    for addr, deg in scored[:args.n]:
        print(f"  {addr}   (so giao dich trong graph: {deg})")


if __name__ == "__main__":
    main()
