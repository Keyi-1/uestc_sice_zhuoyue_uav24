clear all;close all;
n=2;
m=20;
p=2;
X=[0,0,1,1;0,1,0,1];
D=[0,1,1,0;1,0,1,0];
%参数初始化
Len=length(X);
W1=randn(m,n);
b1=randn(m,1);
W2=randn(p,m);
b2=randn(p,1);
Num=20000;
mu=2;
Err=zeros(Num,1);
for ii=1:Num
    k=randi(Len);
    x=X(:,k);
    d=D(:,k);
    %%NN
    z2=W1*x+b1;
    a2=1./(1+exp(-z2));
    z3=W2*a2+b2;
    y=1./(1+exp(-z3));
    %%training
    e=d-y;
    g1=e.*y.*(1-y);
    g2=a2.*(1-a2);
    b2=b2+mu*g1;
    W2=W2+mu*g1*a2';
    b1=b1+mu*(W2'*g1).*g2;
    W1=W1+mu*(W2'*g1).*g2*x';
    Err(ii)=norm(e);
end

%test
for k=1:Len
    x=X(:,k);
    z2=W1*x+b1;
    a2=1./(1+exp(-z2));
    z3=W2*a2+b2;
    Y(:,k)=1./(1+exp(-z3));
end

figure,hold on;
plot(X,D,'o');
plot(X,Y,'*');
legend('Initial','NN');
figure,
plot(Err);