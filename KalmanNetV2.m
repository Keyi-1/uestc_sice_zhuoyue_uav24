clear;close all;
%%创建SS状态
Len=2000;
m=3; %状态维度
n=2; %观测维度
p=0.9; %噪声概率
ratio=0.8; %分割训练集和测试集的比率
Num=10; %多次循环取均值

Ak=randn(m,m);Ak=orth(Ak); %状态转移矩阵
Ck=randn(n,m); %观测与状态关系矩阵

Xk=zeros(m,Len);
Yk=zeros(n,Len);

idim=2*m+n; %bpnn输入维度 deltay+deltax1+deltax2
odim=m*n; %bpnn输出维度 K_all展开

%神经网络架构bpnn
hide=100; %隐藏层神经元
train_time=500; %训练轮数
mu=0.001; %学习率
W1=2*randn(hide,idim)-1;
W2=2*randn(odim,hide)-1;
b1=2*randn(hide,1)-1;
b2=2*randn(odim,1)-1;

for kk=1:Num
Wk=randn(m,Len)*0.3; %状态噪声
Flag1=kron(rand(1,Len),ones(n,1));
V1=randn(n,Len)*0.1;
V2=randn(n,Len)*10;
Vk=(Flag1<p).*V1+(Flag1>p).*V2; %观测噪声

Xk(:,1)=randn(m,1); %设定初状态
Yk(:,1)=Ck*Xk(:,1)+Vk(:,1); %设定观测初始状态

for i=2:Len
    Xk(:,i)=Ak*Xk(:,i-1)+Wk(:,i);
    Yk(:,i)=Ck*Xk(:,i)+Vk(:,i);
end

Q=Wk*Wk'/Len;
R=Vk*Vk'/Len;

%%KF算法
X_prior=zeros(m,Len);%先验估计
X_post=randn(m,Len); %后验估计
K_all=zeros(m,n,Len);
Pe=eye(m,m); %后验协方差
Dyt=Yk(:,1)-zeros(n,1);

for i=2:Len
    X_h=Ak*X_post(:,i-1); %公式3a x_h对应x^t|t-1(先验估计)
    P1=Ak*Pe*Ak'+Q; %公式3b

    Y_h=Ck*X_h; %公式4a
    S=Ck*P1*Ck'+R; %公式4b

    K=P1*Ck'*pinv(S); %公式6

    Dyt=Yk(:,i)-Y_h; %公式7

    X_post(:,i)=X_h+K*Dyt; %公式5a
    Pe=P1-K*S*K'; %公式5b

    X_prior(:,i)=X_h;
    K_all(:,:,i)=K;
end

ilen=50; %计算均值，方差的数据量
X_cal=zeros(idim,ilen-1);
Y_cal=zeros(odim,ilen-1);

for i=3:ilen+1
    F1=Yk(:,i-1)-Yk(:,i-2);
    F3=X_post(:,i-1)-X_post(:,i-2);
    F4=X_post(:,i-1)-X_prior(:,i-1);

    X_cal(:,i-2)=[F1;F3;F4];
    Y_cal(:,i-2)=reshape(K_all(:,:,i),[odim,1]);
end

%X Y的统计量
X_mean=mean(X_cal,2); %均值
X_std=std(X_cal,0,2); %方差
Y_mean=mean(Y_cal,2); %均值
Y_std=std(Y_cal,0,2); %方差

clear X_cal;clear Y_cal;

%状态变量初始化
X_n_post=randn(m,Len);
X_n_prior=randn(m,Len);
X_kf_post=randn(m,Len);
X_kf_prior=randn(m,Len);
Pe_kf=eye(m,m);

%用Kalman的值初始化前2步状态
X_n_post(:,1)=X_post(:,1);
X_n_post(:,2)=X_post(:,2);
X_n_prior(:,2)=X_prior(:,2);
X_kf_post(:,1)=X_post(:,1);
X_kf_post(:,2)=X_post(:,2);
X_kf_prior(:,2)=X_prior(:,2);

%%对bpnn进行训练
%for jj=1:train_time
    for i=3:floor(Len*ratio)
        F1=Yk(:,i-1)-Yk(:,i-2);
        F3=X_n_post(:,i-1)-X_n_post(:,i-2);
        F4=X_n_post(:,i-1)-X_n_prior(:,i-1);

        x=[F1; F3; F4];
        x=(x-X_mean)./X_std; %归一化

        z2=W1*x+b1;
        a2=1./(1+exp(-z2));
        z3=W2*a2+b2;
        k_h=1./(1+exp(-z3));
        k_h=k_h.*Y_std+Y_mean; %反归一化
        K_n=reshape(k_h,[m,n]); %还原K_n维度

        %更新第t步状态
        X_n_prior(:,i)=Ak*X_n_post(:,i-1); % 第t步先验
        Y_n=Ck*X_n_prior(:,i); %第t步观测预测
        Dyt_n=Yk(:,i)-Y_n;
        X_n_post(:,i)=X_n_prior(:,i)+K_n*Dyt_n; % 第t步后验

        %式11
        Dxt_n=Xk(:,i)-X_n_prior(:,i);
        dedK=2*(K_n*Dyt_n-Dxt_n)*Dyt_n';
        dedK=reshape(dedK,[m*n,1]);
        dedK=dedK./Y_std;

        if norm(dedK) > 1
            dedK=dedK/norm(dedK);
        end

        %梯度
        g1=dedK.*k_h.*(1-k_h);
        g2=a2.*(1-a2);
        b2=b2-mu*g1; 
        W2=W2-mu*g1*a2'; 
        b1=b1-mu*(W2'*g1).*g2;
        W1=W1-mu*((W2'*g1).*g2)*x';
    end
%end

%%新加使用训练集的后验估计对X_post X_prior进行初始化
test_original_indices = floor(Len*ratio)+1:Len; % 测试集
num_test=length(test_original_indices);
for ii=test_original_indices(1)-2:test_original_indices(1)-1
    X_n_post(:, ii) = X_post(:, ii);
    X_n_prior(:, ii) = X_prior(:, ii);
    X_kf_post(:, ii) = X_post(:, ii);
    X_kf_prior(:, ii) = X_prior(:, ii);
end

errKalmanNet=zeros(Num,num_test);
errKalman=zeros(Num,num_test);

for ii=1:num_test
    current_idx=test_original_indices(ii);

    if current_idx>2
        %%test
        F1=Yk(:,current_idx-1)-Yk(:,current_idx-2);
        F3=X_n_post(:,current_idx-1)-X_n_post(:,current_idx-2);
        X_n_prior_p = Ak * X_n_post(:, current_idx-1);
        F4=X_n_post(:,current_idx-1)-X_n_prior_p;

        x=[F1;F3;F4];
        x=(x-X_mean)./X_std;

        z2=W1*x+b1;
        a2=1./(1+exp(-z2));
        z3=W2*a2+b2;
        k_h=1./(1+exp(-z3));
        k_h=k_h.*Y_std+Y_mean; %反归一化
        K_n=reshape(k_h,[m,n]); %还原K_n维度

        %errorKarmanNet
        X_n_prior(:,current_idx)=Ak*X_n_post(:,current_idx-1);
        Y_n=Ck*X_n_prior(:,current_idx);
        Dyt_n=Yk(:,current_idx)-Y_n;
        X_n_post(:,current_idx)=X_n_prior(:,current_idx)+K_n*Dyt_n;
        errKalmanNet(kk,ii)=norm(Xk(:,current_idx)-X_n_post(:,current_idx));

        %errorKalman
        X_kf_prior=Ak*X_kf_post(:,current_idx-1); %公式3a x_h对应x^t|t-1(先验估计)
        P1=Ak*Pe_kf*Ak'+Q; %公式3b

        Y_h=Ck*X_kf_prior; %公式4a
        S=Ck*P1*Ck'+R; %公式4b

        K=P1*Ck'*pinv(S); %公式6

        Dyt=Yk(:,current_idx)-Y_h; %公式7

        X_kf_post(:,current_idx)=X_kf_prior+K*Dyt; %公式5a
        Pe_kf=P1-K*S*K'; %公式5b
        errKalman(kk,ii)=norm(Xk(:,current_idx)-X_kf_post(:,current_idx));
    end
end
end

figure;
plot(log(mean(errKalman)),'LineWidth',1);hold on;
plot(log(mean(errKalmanNet)),'LineWidth',1);
xlabel('时序');
ylabel('log_1_0err');
legend('Kalman','KalmanNet');
