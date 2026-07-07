"""
Kiem tra 1 dia chi co nam trong tap phishing nodes cua MulDiGraph.pkl khong,
va so sanh dac trung tinh tu GRAPH (luc train) voi dac trung tinh LIVE tu Etherscan.

Chay: python check_address.py <dia_chi> --pkl_file "C:\\...\\MulDiGraph.pkl"
"""

import argparse
import pickle


def get_txns_for_node(G, node):
    txns = []
    for u, v, data in G.in_edges(node, data=True):
        amount = data.get("amount", data.get("weight", 0))
        ts = data.get("timestamp", 0)
        txns.append({"from": u, "to": v, "value_eth": float(amount), "timestamp": int(ts)})
    for u, v, data in G.out_edges(node, data=True):
        amount = data.get("amount", data.get("weight", 0))
        ts = data.get("timestamp", 0)
        txns.append({"from": u, "to": v, "value_eth": float(amount), "timestamp": int(ts)})
    return txns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("address")
    parser.add_argument("--pkl_file", required=True)
    args = parser.parse_args()
    addr = args.address.lower()

    print("Dang doc MulDiGraph.pkl...")
    with open(args.pkl_file, "rb") as f:
        G = pickle.load(f)

    if addr not in G:
        print(f"\n>>> Dia chi {addr} KHONG nam trong graph (khong duoc XBlock crawl toi).")
        print(">>> Test tren dia chi nay KHONG danh gia duoc model, vi model chua bao gio thay du lieu nay.")
        return

    node_data = G.nodes[addr]
    is_phishing = node_data.get("isp") in (1, True, "1")
    print(f"\n>>> Dia chi CO trong graph. Nhan trong XBlock: {'PHISHING (isp=1)' if is_phishing else 'KHONG PHAI PHISHING (isp=0)'}")

    txns = get_txns_for_node(G, addr)
    print(f">>> So giao dich co trong GRAPH luc train: {len(txns)}")
    if txns:
        ts_list = sorted(t["timestamp"] for t in txns if t["timestamp"] > 0)
        if ts_list:
            import datetime
            first = datetime.datetime.utcfromtimestamp(ts_list[0])
            last = datetime.datetime.utcfromtimestamp(ts_list[-1])
            print(f">>> Khoang thoi gian giao dich TRONG GRAPH: {first} -> {last}")

    print("\nSo sanh voi ket qua Etherscan (782 hay 842 giao dich, 4.5 nam) o tren:")
    print("Neu so luong trong GRAPH << so luong tren Etherscan hien tai,")
    print("=> model chi thay 1 lat cat nho (snapshot ~2019) cua dia chi nay,")
    print("=> tra cuu live keo theo ca lich su sau nay lam LOANG tin hieu bat thuong ban dau.")


if __name__ == "__main__":
    main()
