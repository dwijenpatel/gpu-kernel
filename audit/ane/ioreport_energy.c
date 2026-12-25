// Sudo-less cumulative counters via libIOReport: "Energy Model" plus "AMC Stats" (DRAM bytes per agent).
// Build: clang -O2 -dynamiclib -framework CoreFoundation -lIOReport -o libior.dylib ioreport_energy.c
// ior_open() once; ior_sample(buf,n) writes "channel\tunit\tcumulative\n" lines.
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <string.h>
typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern void IOReportMergeChannels(CFMutableDictionaryRef, CFMutableDictionaryRef, CFTypeRef);
static IOReportSubscriptionRef sub; static CFMutableDictionaryRef subbed;
int ior_open(void) {
  CFMutableDictionaryRef c = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
  if (!c) return -1;
  CFMutableDictionaryRef b = IOReportCopyChannelsInGroup(CFSTR("AMC Stats"), CFSTR("Perf Counters"), 0, 0, 0);
  if (b) IOReportMergeChannels(c, b, NULL);
  sub = IOReportCreateSubscription(NULL, c, &subbed, 0, NULL);
  return sub ? 0 : -2;
}
int ior_sample(char *buf, int n) {
  CFDictionaryRef s = IOReportCreateSamples(sub, subbed, NULL);
  if (!s) return -1;
  CFArrayRef a = CFDictionaryGetValue(s, CFSTR("IOReportChannels"));
  int off = 0; buf[0] = 0;
  for (CFIndex i = 0; a && i < CFArrayGetCount(a) && off < n - 200; i++) {
    CFDictionaryRef ch = CFArrayGetValueAtIndex(a, i);
    char nm[96] = "?", u[32] = "?";
    CFStringRef x = IOReportChannelGetChannelName(ch), y = IOReportChannelGetUnitLabel(ch);
    if (x) CFStringGetCString(x, nm, sizeof nm, kCFStringEncodingUTF8);
    if (y) CFStringGetCString(y, u, sizeof u, kCFStringEncodingUTF8);
    off += snprintf(buf + off, n - off, "%s\t%s\t%lld\n", nm, u, IOReportSimpleGetIntegerValue(ch, 0));
  }
  CFRelease(s);
  return off;
}
