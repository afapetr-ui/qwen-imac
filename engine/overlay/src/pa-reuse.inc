// Fixed total budget for expert rows, priced in actual 4 KiB pages.
// Only scores for this CPU context are kept. No prompts or model values are recorded.
struct Reuse {
    static constexpr int initial=105;
    struct Item {float benefit; int ix;};
    std::array<Item,40*256> order{};
    std::array<std::array<float,256>,40> history{},priority{};
    std::array<int,40> pages{},target{};
    int budget=0, charged=0, peak=0, updates=0;
    bool last_was_input=false;
    bool init(){
        budget=charged=peak=updates=0;
        for(int l=0;l<40;l++){
            if(pages[l]!=306 && pages[l]!=332)return false;
            target[l]=initial;
            budget+=initial*pages[l];
        }
        return budget==1328880;
    }
    void redistribute(){
        // Avoided I/O for a hit and the memory cost of the row have the same
        // byte factor. Sort by estimated access rate, charge the real row size.
        int n=0;
        for(int l=0;l<40;l++)for(int k=0;k<256;k++)
            order[n++]={history[l][k],l*256+k};
        std::sort(order.begin(),order.end(),[](const Item&a,const Item&b){
            return a.benefit>b.benefit || (a.benefit==b.benefit && a.ix<b.ix);
        });
        int left=budget;
        target.fill(0);
        for(const auto &a:order){
            if(left<306 || a.benefit<=0.f)break;
            int l=a.ix/256;
            if(pages[l]<=left && target[l]<196){target[l]++;left-=pages[l];}
        }
        // A target is a preference. The hard check on live charges below
        // takes precedence even while other layers still hold their old rows.
        for(int &t:target)t=std::max(20,t);
        ++updates;
    }
    // Only 40 x 256 routing counts are kept, never the tokens or their order.
    std::array<std::array<uint16_t,256>,40> recent{};
    std::array<int,40> previous{};
    int repeated=0;
    void observe(int l,int width,const uint16_t *freq){
        if(l==0){
            if(last_was_input)redistribute();
            last_was_input=width>8;
        }
        const bool input=width>8;
        const int last=previous[l];
        bool similar=last>=96 && width>=96 && width<=2*last && last<=2*width;
        if(similar) {
            // Eight expert selections per token. Require more than half
            // the normalised assignments to overlap for this layer.
            int overlap=0;
            for(int k=0;k<256;k++)
                overlap+=std::min(int(freq[k]),int(recent[l][k])*width/last);
            similar=overlap>4*width;
        }
        repeated+=int(similar);
        for(int k=0;k<256;k++){
            float &v=history[l][k];
            const float current=std::sqrt(float(freq[k]));
            if(similar){
                // Count presence separately from repeated uses within each
                // input. This limits the influence of a single common token.
                const float prior=std::sqrt(float(recent[l][k]));
                const int present=(freq[k]!=0)+(recent[l][k]!=0);
                v=.8f*v+.5f*(present+.17f*(current+prior));
            }else{
                v*=input?.86f:.97f;
                if(freq[k])v+=current*(input?1.f:.5f);
            }
            priority[l][k]=v+((freq[k] && !input)?1.f:0.f);
            if(input)recent[l][k]=freq[k];
        }
        if(input)previous[l]=width;
    }
    // At most one layer may temporarily have more than its allowance, while
    // the current calculation is consuming its selected expert rows.
    int allowed(int l,int n) const{
        int other=charged-n*pages[l];
        if(other<0 || other>budget || !pages[l])return -1;
        return std::min(target[l],(budget-other)/pages[l]);
    }
};
