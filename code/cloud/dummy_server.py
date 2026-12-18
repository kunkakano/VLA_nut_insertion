import pickle, socket, struct, numpy as np
def recv(s):
    h=b''
    while len(h)<4: h+=s.recv(4-len(h))
    n=struct.unpack('>I',h)[0]; d=b''
    while len(d)<n: d+=s.recv(n-len(d))
    return pickle.loads(d)
def send(s,o):
    d=pickle.dumps(o,protocol=4); s.sendall(struct.pack('>I',len(d))+d)
srv=socket.socket(); srv.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
srv.bind(('127.0.0.1',9998)); srv.listen(4)
while True:
    conn,_=srv.accept()
    try:
        while True:
            r=recv(conn)
            if r is None: break
            if r.get('cmd')=='ping': send(conn,{'ok':True}); continue
            send(conn,{'actions':np.random.uniform(-0.2,0.2,size=(50,7)).astype(np.float32),'infer_s':0.0})
    except Exception:
        pass
    finally:
        conn.close()
