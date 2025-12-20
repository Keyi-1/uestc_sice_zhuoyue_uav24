clear;close all;
%%创建SS状态
Len=2000;
m=3; %状态维度
n=2; %观测维度
rng(43);
p=0.9; %噪声概率
Num=5000; %多次循环取均值

Ak=rand(m,m);Ak=orth(Ak); %状态转移矩阵
Ck=rand(n,m); %观测与状态关系矩阵

Xk=zeros(m,Len);
Yk=zeros(n,Len);

idim=2*m+n; %bpnn输入维度 deltay+deltax1+deltax2
odim=m*n; %bpnn输出维度 K_all展开

% 神经网络架构bpnn
hide=20; %隐藏层神经元
mu=0.01; %学习率
% W1=2*rand(hide,idim)-1;
% W2=2*rand(odim,hide)-1;
% b1=2*rand(hide,1)-1;
% b2=2*rand(odim,1)-1;
W1=randn(hide,idim);
W2=randn(odim,hide);
b1=randn(hide,1);
b2=randn(odim,1);

% 记录损失
loss_history = zeros(Num, 1);

for kk=1:Num
    Wk=randn(m,Len)*rand(); %状态噪声
    %Wk=randn(m,Len)*0.1; %状态噪声
    Flag1=kron(rand(1,Len),ones(n,1));
    V1=randn(n,Len)*0.1;
    V2=randn(n,Len)*10;
    Vk=(Flag1<p).*V1+(Flag1>p).*V2; %观测噪声
    Q=Wk*Wk'/Len;
    R=Vk*Vk'/Len;

    Xk(:,1)=randn(m,1); %设定初状态
    Yk(:,1)=Ck*Xk(:,1)+Vk(:,1); %设定观测初始状态
    %状态变量估计初始化
    X_n_post=randn(m,Len);
    X_n_prior=randn(m,Len);
    K_n=randn(m,n);
    
    total_loss = 0; % 初始化累计损失
    
    for i=2:Len
        if i<3
            Xk(:,i)=Ak*Xk(:,i-1)+Wk(:,i);
            Yk(:,i)=Ck*Xk(:,i)+Vk(:,i);
            X_n_post(:,i)=X_n_prior(:,i);
        else
            Xk(:,i)=Ak*Xk(:,i-1)+Wk(:,i);
            Yk(:,i)=Ck*Xk(:,i)+Vk(:,i);
            F1=Yk(:,i)-Yk(:,i-1);
            F3=X_n_post(:,i-1)-X_n_post(:,i-2);
            X_n_prior(:,i-1)=Ak*X_n_post(:,i-2);
            F4=X_n_post(:,i-1)-X_n_prior(:,i-1);
            x=[F1;F3;F4];

            z2=W1*x+b1;
            a2=1./(1+exp(-z2));
            z3=W2*a2+b2;
            k_h=1./(1+exp(-z3));
            K_n=reshape(k_h,[m,n]);

            X_n_prior(:,i)=Ak*X_n_post(:,i-1); % 第t步先验
            Y_n=Ck*X_n_prior(:,i); %第t步观测预测
            Dyt_n=Yk(:,i)-Y_n;
            X_n_post(:,i)=X_n_prior(:,i)+K_n*Dyt_n; % 第t步后验
    
            %式11
            Dxt_n=Xk(:,i)-X_n_prior(:,i);
            dedK=2*(K_n*Dyt_n-Dxt_n)*Dyt_n';
            dedK=reshape(dedK,[m*n,1]);

            if norm(dedK) > 1
                dedK=dedK/norm(dedK);
            end

            % 计算当前步的损失并累加
            loss_i = norm(K_n * Dyt_n - Dxt_n)^2;
            total_loss = total_loss + loss_i;

            %梯度
            g1=dedK.*k_h.*(1-k_h);
            g2=a2.*(1-a2);
            b2=b2-mu*g1; 
            W2=W2-mu*g1*a2'; 
            b1=b1-mu*(W2'*g1).*g2;
            W1=W1-mu*((W2'*g1).*g2)*x';
        end
    end
    
    % 记录平均损失
    loss_history(kk) = total_loss / (Len-2); % 因为从第3步开始计算损失
    
    % 打印进度
    if mod(kk,50)==0
        fprintf('训练周期 %d/%d, 平均损失: %.4f\n', kk, Num, loss_history(kk));
    end
end

% 绘制损失曲线
figure;
plot(1:Num, loss_history);
xlabel('训练周期');
ylabel('平均损失');
title('训练损失曲线');

Num2=100;
errKalmanNet=zeros(Num2,Len);
errKalman=zeros(Num2,Len);

for kk=1:Num2
    %Wk=randn(m,Len)*0.1; %状态噪声
    Wk=randn(m,Len)*rand();
    Flag1=kron(rand(1,Len),ones(n,1));
    V1=randn(n,Len)*0.1;
    V2=randn(n,Len)*10;
    Vk=(Flag1<p).*V1+(Flag1>p).*V2; %观测噪声

    Q=Wk*Wk'/Len;
    R=Vk*Vk'/Len;

    Xk(:,1)=randn(m,1); %设定初状态
    Yk(:,1)=Ck*Xk(:,1)+Vk(:,1); %设定观测初始状态

    for i=2:Len
        Xk(:,i)=Ak*Xk(:,i-1)+Wk(:,i);
        Yk(:,i)=Ck*Xk(:,i)+Vk(:,i);
    end

    %%test
    X_n_post=randn(m,Len);
    X_kf_post=X_n_post;
    Pe_kf=eye(m,m);
    for k=3:Len
        X_kf_prior=Ak*X_kf_post(:,k-1);
        P1=Ak*Pe_kf*Ak'+Q; %公式3b
        Y_h=Ck*X_kf_prior; %公式4a
        S=Ck*P1*Ck'+R; %公式4b
        K=P1*Ck'*pinv(S); %公式6
        Dyt=Yk(:,k)-Y_h; %公式7
        X_kf_post(:,k)=X_kf_prior+K*Dyt; %公式5a
        Pe_kf=P1-K*S*K';
        errKalman(kk,k)=norm(Xk(:,k)-X_kf_post(:,k));

        %errorKalmanNet
        % F1=Yk(:,i)-Yk(:,i-1);
        % F3=X_n_post(:,i-1)-X_n_post(:,i-2);
        % X_n_prior(:,i-1)=Ak*X_n_post(:,i-2);
        % F4=X_n_post(:,i-1)-X_n_prior(:,i-1);

        F1=Yk(:,k)-Yk(:,k-1);
        F3=X_n_post(:,k-1)-X_n_post(:,k-2);
        X_n_prior_p=Ak*X_n_post(:,k-2);
        F4=X_n_post(:,k-1)-X_n_prior_p;

        x=[F1;F3;F4];

        z2=W1*x+b1;
        a2=1./(1+exp(-z2));
        z3=W2*a2+b2;
        k_h=1./(1+exp(-z3));
        K_n=reshape(k_h,[m,n]); %还原K_n维度
        X_n_prior_p=Ak*X_n_post(:,k-1);
        Y_n=Ck*X_n_prior_p;
        Dyt_n=Yk(:,k)-Y_n;
        X_n_post(:,k)=X_n_prior_p+K_n*Dyt_n;
        errKalmanNet(kk,k)=norm(Xk(:,k)-X_n_post(:,k));
    end
end

figure;
plot(mean(errKalman),'LineWidth',0.5);hold on;
plot(mean(errKalmanNet),'LineWidth',0.5);
mean(errKalman(:))
mean(errKalmanNet(:))
xlabel('时序');
ylabel('err不取对数');
legend('Kalman','KalmanNet');