clear;
n=3;
m=2;

Ak=randn(n,n); Ak=orth(Ak);
Ck=randn(m,n);

L=2000;
Num=100;
p=0.9;

errk=zeros(Num,L);
errk2=zeros(Num,L);
errk3=zeros(Num,L);
errk4=zeros(Num,L);
errk5=zeros(Num,L);

for ii=1:Num        %求平均
    Wk=randn(n,L)*0.1;
    Vk=randn(m,L)*0.2;
    V1=randn(m,L)*0.1;
    V2=randn(m,L)*10;
    W1=randn(n,L)*0.2;
    W2=randn(n,L)*5;
    %Flag1=rand(1,L);
    %Flag=[Flag1;Flag1];
    Flag1=kron(rand(1,L),ones(m,1));
    Flag2=kron(rand(1,L),ones(n,1));
    Vk=(Flag1<p).*V1+(Flag1>p).*V2;
    %添加Wk也为非高斯
    Wk=(Flag2<p).*W1+(Flag2>p).*W2;
    R1=V1*V1'/L;
    R2=V2*V2'/L;
    Q1=W1*W1'/L;
    Q2=W2*W2'/L;

    Qk=Wk*Wk'/L;
    Rk=Vk*Vk'/L;

    Xk=zeros(n,L);
    Yk=zeros(m,L);

    for k=2:L
        Xk(:,k)=Ak*Xk(:,k-1)+Wk(:,k);
        Yk(:,k)=Ck*Xk(:,k)+Vk(:,k);
    end

    %%Karman filtering
    Xe=randn(n,L);
    Pe=eye(n,n);

    for k=2:L
        Xk1=Ak*Xe(:,k-1);
        Pk1=Ak*Pe*Ak'+Qk;
        Gk=Pk1*Ck'*inv(Rk+Ck*Pk1*Ck');
        Xe(:,k)=Xk1+Gk*(Yk(:,k)-Ck*Xk1);
        errk(ii,k)=norm(Xk(:,k)-Xe(:,k));
    end

    %%BIKF 23 IEEE TSME R nonGaussian
    Xe=randn(n,L);
    Pe=eye(n,n);

    for k=2:L
        Xk1=Ak*Xe(:,k-1);
        Pk1=Ak*Pe*Ak'+Qk;
        ek=Yk(:,k)-Ck*Xk1;
        S1=R1+Ck*Pk1*Ck';
        S2=R2+Ck*Pk1*Ck';
        Ps1=1/sqrt(det(S1))*exp(-1/2*ek'*inv(S1)*ek);
        Ps2=1/sqrt(det(S2))*exp(-1/2*ek'*inv(S2)*ek);
        if Ps1>Ps2
            Rkk=R1;
        else
            Rkk=R2;
        end

        Gk=Pk1*Ck'*inv(Rkk+Ck*Pk1*Ck');
        Pe=Pk1-Gk*Ck*Pk1;
        Xe(:,k)=Xk1+Gk*ek;
        errk2(ii,k)=norm(Xk(:,k)-Xe(:,k));
    end

    %%BIKF 23 IEEE TSME Q R both nonGaussian
    Xe=randn(n,L);
    Pe=eye(n,n);

    for k=2:L
        Xk1=Ak*Xe(:,k-1);
        Pk1=Ak*Pe*Ak'+Q1;
        Pk2=Ak*Pe*Ak'+Q2;
        ek=Yk(:,k)-Ck*Xk1;

        S11=R1+Ck*Pk1*Ck';
        S12=R2+Ck*Pk1*Ck';
        S21=R1+Ck*Pk2*Ck';
        S22=R2+Ck*Pk2*Ck';

        Ps11=1/sqrt(det(S11))*exp(-1/2*ek'*inv(S11)*ek);
        Ps12=1/sqrt(det(S12))*exp(-1/2*ek'*inv(S12)*ek);
        Ps21=1/sqrt(det(S21))*exp(-1/2*ek'*inv(S21)*ek);
        Ps22=1/sqrt(det(S22))*exp(-1/2*ek'*inv(S22)*ek);

        if Ps11>Ps12&&Ps11>Ps21&&Ps11>Ps22
            Rkk=R1;Pkk=Pk1;
        elseif Ps12>Ps11&&Ps12>Ps21&&Ps12>Ps22
            Rkk=R2;Pkk=Pk1;
        elseif Ps21>Ps11&&Ps21>Ps12&&Ps21>Ps22
            Rkk=R1;Pkk=Pk2;
        else
            Rkk=R2;Pkk=Pk2;
        end

        Gk=Pkk*Ck'*inv(Rkk+Ck*Pkk*Ck');
        Pe=Pkk-Gk*Ck*Pkk;
        Xe(:,k)=Xk1+Gk*ek;
        errk3(ii,k)=norm(Xk(:,k)-Xe(:,k));
    end

    %%unknown QR,18j IEEE TAC Pkk_QR
    tao_t=0.9;
    tao_u=0.2;
    Qk=eye(n,n);
    Rk=eye(m,m);
    Xe=randn(n,1);
    Pe=eye(n,n);

    for k=2:L
        Xk1=Ak*Xe;
        Pk1=Ak*Pe*Ak'+Qk;
        Xe=Xk1;Pe=Pk1;

        for jj=1:10
            AA=(Xe-Xk1)*(Xe-Xk1)'+Pe;
            Bk=(Yk(:,k)-Ck*Xe)*(Yk(:,k)-Ck*Xe)'+Ck*Pe*Ck';
            Pke=(AA+tao_t*Pk1)/(tao_t+1);
            Rkk=(Bk+tao_u*Rk)/(tao_u+1);
            Gk=Pke*Ck'*inv(Rkk+Ck*Pke*Ck');
            Pe=Pke-Gk*Ck*Pke;
            Xe=Xk1+Gk*(Yk(:,k)-Ck*Xk1);
        end

        errk4(ii,k)=norm(Xk(:,k)-Xe);
    end

    %%BIKF based on IMM
    %定义P矩阵参量
    beta1=0.8;beta2=0.2;
    %公式21
    P_h=[beta1,beta2;beta1,beta2];%P_h对应P~

    Xe=randn(n,1);
    Pe=eye(n,n);

    %公式22
    gamma1=beta1;gamma2=beta2;
    Xe1=Xe;Xe2=Xe;%Xe1 Xe2对应x_head
    Pe1=Pe;Pe2=Pe;
    
    for k=2:L
       %公式23
       c_j1=P_h(1,1)*gamma1+P_h(2,1)*gamma2;
       c_j2=P_h(1,2)*gamma1+P_h(2,2)*gamma2;

       gamma11=P_h(1,1)*gamma1/c_j1;
       gamma12=P_h(1,2)*gamma1/c_j2;
       gamma21=P_h(2,1)*gamma2/c_j1;
       gamma22=P_h(2,2)*gamma2/c_j2;

       %公式24 X_j1 X_j2对应X-1 X-2
       X_j1=Xe1*gamma11+Xe2*gamma21;
       X_j2=Xe1*gamma12+Xe2*gamma22;
       
       %公式25 P_j1 P_j2对应P-1 P-2
       P_j1=gamma11*(Pe1+(Xe1-X_j1)*(Xe1-X_j1)')+gamma21*(Pe2+(Xe2-X_j1)*(Xe2-X_j1)');
       P_j2=gamma12*(Pe1+(Xe1-X_j2)*(Xe1-X_j2)')+gamma22*(Pe2+(Xe2-X_j2)*(Xe2-X_j2)');

       %公式27
       Xkk1=Ak*X_j1;
       Xkk2=Ak*X_j2;
       Pkk1=Ak*P_j1*Ak'+Qk;%Pkk1对应P1_k|k-1
       Pkk2=Ak*P_j2*Ak'+Qk;%Pkk2对应P2_k|k-1

       Ve1=Yk(:,k)-Ck*Xkk1;
       Ve2=Yk(:,k)-Ck*Xkk2;
       Sk1=Ck*Pkk1*Ck'+R1;
       Sk2=Ck*Pkk2*Ck'+R2;

       K1=Pkk1*Ck'*pinv(Sk1);
       K2=Pkk2*Ck'*pinv(Sk2);

       %公式26
       Xe1=Xkk1+K1*Ve1;%Xkk1对应x1_headk|k-1
       Xe2=Xkk2+K2*Ve2;%Xkk2对应x2_headk|k-1

       %公式28
       Pe1=Pkk1-K1*Sk1*K1';
       Pe2=Pkk2-K2*Sk2*K2';

       %公式29
       G1=c_j1/sqrt((2*pi)^m*det(Sk1))*exp(-1/2*Ve1'*inv(Sk1)*Ve1);
       G2=c_j2/sqrt((2*pi)^m*det(Sk2))*exp(-1/2*Ve2'*inv(Sk2)*Ve2);

       %公式30
       gamma1=G1/(G1+G2);
       gamma2=G2/(G1+G2);

       %公式31
       Xe=gamma1*Xe1+gamma2*Xe2;

       errk5(ii,k)=norm(Xk(:,k)-Xe);
    end
end

%figure;plot(Xk(1,:))
figure;plot(mean(errk),'LineWidth',1.5);hold on;
plot(mean(errk2),'LineWidth',1.5);
plot(mean(errk3),'LineWidth',1.5);
plot(mean(errk4),'LineWidth',1.5);
plot(mean(errk5),'LineWidth',1.5);
legend('Karman','BIKF R nonGaussian','BIKF  RQ nonGaussian','unknownQR VBKF','BIKF based on IMM')