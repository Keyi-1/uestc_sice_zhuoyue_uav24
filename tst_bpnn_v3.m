clear all;close all;
%%multi input,multi output
load data_train_slc_5000;
load Test;
x=data_train_slc_5000{1,1};
n=length(x(:));
m=100;
p=10;
%参数初始化
Len=size(data_train_slc_5000,1);
Len_test=size(Test,1);
%W1=randn(m,n);
%b1=randn(m,1);
%W2=randn(p,m);
%b2=randn(p,1);
W1=(2*rand(m,n)-1);
W2=(2*rand(p,m)-1);
b1=(2*rand(m,1)-1);
b2=(2*rand(p,1)-1);
Num=20;
mu=0.2;
for jj=1:Num
    jj
    for ii=1:Len
        k=randi(Len);
        x=data_train_slc_5000{k,1};
        x=x(:);
        x=(x/255-0.5)*2;
        d=zeros(p,1);
        d(data_train_slc_5000{k,2}+1)=1;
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
    end
    %%test
    Num_tst=0;
    for ii=1:Len_test
        x=Test{ii,1};
        x=x(:);
        x=(x/255-0.5)*2;
        %%NN
        z2=W1*x+b1;
        a2=1./(1+exp(-z2));
        z3=W2*a2+b2;
        y=1./(1+exp(-z3));
        [aa,bb]=sort(y);
        if (bb(end)-1)==Test{ii,2}
            Num_tst=Num_tst+1;
        end
    end
    Num_tst/Len_test
end