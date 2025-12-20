close all;clear;

%初始化
len=2000;
p=5;
Num=100;
wo=randn(p,1);
err1=zeros(Num,len);
err2=zeros(Num,len);
err_w=zeros(Num,len);
err_rls=zeros(Num,len);
err_rmc=zeros(Num,len);

for k=1:Num
    Uk=randn(p,len);
    %Vk=0.1*randn(1,len);
    flag=rand(1,len);
    alpha=0.95;
    v1=0.1*randn(1,len);
    v2=5*randn(1,len);
    Vk=(flag<alpha).*v1+(flag>alpha).*v2;

    Dk=wo'*Uk+Vk;

    %%LMS
    mu=0.01;
    w_lms=zeros(p,1);
    for n=1:len
        dn=Dk(n);
        un=Uk(:,n);
        en=dn-w_lms'*un;
        w_lms=w_lms+mu*en*un;
        err1(k,n)=norm(w_lms-wo);
    end

    %%MCC
    mu=0.01;
    sigma=2;
    w_mcc=zeros(p,1);
    for n=1:len
        dn=Dk(n);
        un=Uk(:,n);
        en=dn-w_mcc'*un;
        w_mcc=w_mcc+mu*exp(-en^2/2/sigma^2)*en*un;
        err2(k,n)=norm(w_mcc-wo);
    end

    %%Wiener
    A=Uk';
    b=Dk';
    w_w=inv(A'*A)*A'*b;

    err_w(k,:)=norm(w_w-wo)*ones(1,len);

    %%RLS
    Pn=eye(p);
    lambda=1;
    w_rls=zeros(p,1);
    for n=1:len
        un=Uk(:,n);
        dn=Dk(n);
        en=dn-w_rls'*un;
        kn=Pn*un/(lambda+un'*Pn*un);
        Pn=1/lambda*(Pn-kn*un'*Pn);
        w_rls=w_rls+kn*en;
        err_rls(k,n)=norm(wo-w_rls);
    end

    %%RMC
    Pn=eye(p);
    lambda=1;
    sigma=2;
    w_rmc=zeros(p,1);
    for n=1:len
        un=Uk(:,n);
        dn=Dk(n);
        en=dn-w_rmc'*un;
        kn=Pn*un/(lambda*exp(en^2/2/sigma^2)+un'*Pn*un);
        Pn=1/lambda*(Pn-kn*un'*Pn);
        w_rmc=w_rmc+kn*en;
        err_rmc(k,n)=norm(wo-w_rmc);
    end

end

figure;hold on;
plot(log(mean(err1)),'r');
plot(log(mean(err2)),'b');
plot(log(mean(err_w)),'g');
plot(log(mean(err_rls)),'k');
plot(log(mean(err_rmc)),'m');
legend('LMS','MCC','Wiener','RLS','RMC');