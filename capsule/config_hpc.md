
### conda
conda init bash
source ~/.bashrc

### git
1. ssh-keygen -t ed25519 -C "test@qq.com"
2. cat ~/.ssh/id_ed25519.pub
3. ssh -T git@github.com
4. git config --global user.name "fyyc"
5. git config --global user.email "test@qq.com"


### vpn
1. ssh -R 50000:localhost:7897 -i ~/.ssh/id_rsa_eit root@hpc.eias.ac.cn -p 40142
2. export http_proxy=http://localhost:50000
3. export https_proxy=http://localhost:50000
4. curl -I https://www.google.com
