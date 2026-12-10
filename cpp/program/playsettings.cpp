#include "../program/playsettings.h"

#include "../program/setup.h"

PlaySettings::PlaySettings()
  :initGamesWithPolicy(false),policyInitAreaProp(0.0),startPosesPolicyInitAreaProp(0.0),
   compensateAfterPolicyInitProb(0.0),policyInitGammaShape(1.0),sidePositionProb(0.0),
   policyInitAreaTemperature(1.0),handicapTemperature(1.0),
   compensateKomiVisits(20),komiBidding(false),flipKomiProbWhenNoCompensate(0.0),
   estimateLeadVisits(10),estimateLeadProb(0.0),
   earlyForkGameProb(0.0),earlyForkGameExpectedMoveProp(0.0),forkGameProb(0.0),forkGameMinChoices(1),earlyForkGameMaxChoices(1),forkGameMaxChoices(1),
   sekiForkHackProb(0.0),fancyKomiVarying(false),
   cheapSearchProb(0),cheapSearchVisits(0),cheapSearchTargetWeight(0.0f),
   reduceVisits(false),reduceVisitsThreshold(100.0),reduceVisitsThresholdLookback(1),reducedVisitsMin(0),reducedVisitsWeight(1.0f),
   policySurpriseDataWeight(0.0),valueSurpriseDataWeight(0.0),useSearchValueSurprise(false),scaleDataWeight(1.0),
   useReanalyze(false),reanalyzeProp(0.0),
   reanalyzePolicySurpriseWeight(1.0),reanalyzeValueSurpriseWeight(1.0),reanalyzeSurpriseExponent(1.0),
   reanalyzeUseOutcomeTargets(true),
   recordTreePositions(false),recordTreeThreshold(0),recordTreeTargetWeight(0.0f),
   noResolveTargetWeights(false),
   allowResignation(false),resignThreshold(0.0),resignConsecTurns(1),
   forSelfPlay(false),
   handicapAsymmetricPlayoutProb(0.0),normalAsymmetricPlayoutProb(0.0),maxAsymmetricRatio(2.0),minAsymmetricCompensateKomiProb(0.0),
   dynamicSelfKomiBonusMin(0.0),
   dynamicSelfKomiBonusMax(0.0),
   dynamicSelfKomiWinLossMin(-1.0),
   dynamicSelfKomiWinLossMax(1.0),
   recordTimePerMove(false),
   logSearchTreeOptions(Setup::defaultLogSearchTreeOptions())
{}
PlaySettings::~PlaySettings()
{}

PlaySettings PlaySettings::loadForMatch(ConfigParser& cfg) {
  PlaySettings playSettings;
  playSettings.allowResignation = cfg.getBool("allowResignation");
  if(playSettings.allowResignation) {
    playSettings.resignThreshold = cfg.getDouble("resignThreshold",-1.0,0.0); //Threshold on [-1,1], regardless of winLossUtilityFactor
    playSettings.resignConsecTurns = cfg.getInt("resignConsecTurns",1,100);
  }
  else {
    //Not needed when resignation is off, but a config may still set them for when it is turned on.
    cfg.markKeyUsed("resignThreshold");
    cfg.markKeyUsed("resignConsecTurns");
  }
  playSettings.compensateKomiVisits = cfg.contains("compensateKomiVisits") ? cfg.getInt("compensateKomiVisits",1,10000) : 100;
  playSettings.komiBidding = cfg.contains("komiBidding") ? cfg.getBool("komiBidding") : false;
  playSettings.initGamesWithPolicy =  cfg.contains("initGamesWithPolicy") ? cfg.getBool("initGamesWithPolicy") : false;
  if(playSettings.initGamesWithPolicy) {
    playSettings.policyInitAreaProp = cfg.getDouble("policyInitAreaProp",0.0,1.0);
    playSettings.startPosesPolicyInitAreaProp = cfg.contains("startPosesPolicyInitAreaProp") ? cfg.getDouble("startPosesPolicyInitAreaProp",0.0,1.0) : 0.0;
    playSettings.compensateAfterPolicyInitProb = cfg.contains("compensateAfterPolicyInitProb") ? cfg.getDouble("compensateAfterPolicyInitProb",0.0,1.0) : 1.0;
    playSettings.policyInitGammaShape = cfg.contains("policyInitGammaShape") ? cfg.getDouble("policyInitGammaShape",0.5,100.0) : 1.0;
    playSettings.policyInitAreaTemperature = cfg.contains("policyInitAreaTemperature") ? cfg.getDouble("policyInitAreaTemperature",0.1,5.0) : 1.0;
  }
  playSettings.dynamicSelfKomiBonusMin = cfg.contains("dynamicSelfKomiBonusMin") ? cfg.getDouble("dynamicSelfKomiBonusMin",-100.0,100.0) : 0.0;
  playSettings.dynamicSelfKomiBonusMax = cfg.contains("dynamicSelfKomiBonusMax") ? cfg.getDouble("dynamicSelfKomiBonusMax",-100.0,100.0) : 0.0;
  playSettings.dynamicSelfKomiWinLossMin = cfg.contains("dynamicSelfKomiWinLossMin") ? cfg.getDouble("dynamicSelfKomiWinLossMin",-1.0,1.0) : -1.0;
  playSettings.dynamicSelfKomiWinLossMax = cfg.contains("dynamicSelfKomiWinLossMax") ? cfg.getDouble("dynamicSelfKomiWinLossMax",-1.0,1.0) : 1.0;
  if(playSettings.dynamicSelfKomiBonusMin > playSettings.dynamicSelfKomiBonusMax)
    throw StringError("dynamicSelfKomiBonusMin > dynamicSelfKomiBonusMax");
  if(playSettings.dynamicSelfKomiWinLossMin > playSettings.dynamicSelfKomiWinLossMax)
    throw StringError("dynamicSelfKomiWinLossMin > dynamicSelfKomiWinLossMax");

  playSettings.recordTimePerMove = true;
  playSettings.logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);
  return playSettings;
}

PlaySettings PlaySettings::loadForGatekeeper(ConfigParser& cfg) {
  PlaySettings playSettings;
  if(cfg.contains("komiBidding") && cfg.getBool("komiBidding"))
    throw StringError("komiBidding is only supported for matches");
  playSettings.allowResignation = cfg.getBool("allowResignation");
  if(playSettings.allowResignation) {
    playSettings.resignThreshold = cfg.getDouble("resignThreshold",-1.0,0.0); //Threshold on [-1,1], regardless of winLossUtilityFactor
    playSettings.resignConsecTurns = cfg.getInt("resignConsecTurns",1,100);
  }
  else {
    //Not needed when resignation is off, but a config may still set them for when it is turned on.
    cfg.markKeyUsed("resignThreshold");
    cfg.markKeyUsed("resignConsecTurns");
  }
  playSettings.compensateKomiVisits = cfg.contains("compensateKomiVisits") ? cfg.getInt("compensateKomiVisits",1,10000) : 100;
  playSettings.logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);
  return playSettings;
}

PlaySettings PlaySettings::loadForSelfplay(ConfigParser& cfg, bool isDistributed) {
  PlaySettings playSettings;
  if(cfg.contains("komiBidding") && cfg.getBool("komiBidding"))
    throw StringError("komiBidding is only supported for matches");
  playSettings.initGamesWithPolicy = cfg.getBool("initGamesWithPolicy");
  playSettings.policyInitAreaProp = cfg.contains("policyInitAreaProp") ? cfg.getDouble("policyInitAreaProp",0.0,1.0) : 0.04;
  playSettings.startPosesPolicyInitAreaProp = cfg.contains("startPosesPolicyInitAreaProp") ? cfg.getDouble("startPosesPolicyInitAreaProp",0.0,1.0) : 0.0;
  playSettings.compensateAfterPolicyInitProb = cfg.getDouble("compensateAfterPolicyInitProb",0.0,1.0);
  playSettings.policyInitGammaShape = cfg.contains("policyInitGammaShape") ? cfg.getDouble("policyInitGammaShape",0.5,100.0) : 1.0;
  playSettings.sidePositionProb =
    //forkSidePositionProb is the legacy name, included for backward compatibility
    (cfg.contains("forkSidePositionProb") && !cfg.contains("sidePositionProb")) ?
    cfg.getDouble("forkSidePositionProb",0.0,1.0) : cfg.getDouble("sidePositionProb",0.0,1.0);

  playSettings.policyInitAreaTemperature = cfg.contains("policyInitAreaTemperature") ? cfg.getDouble("policyInitAreaTemperature",0.1,5.0) : 1.0;
  playSettings.handicapTemperature = cfg.contains("handicapTemperature") ? cfg.getDouble("handicapTemperature",0.1,5.0) : 1.0;

  playSettings.compensateKomiVisits = cfg.contains("compensateKomiVisits") ? cfg.getInt("compensateKomiVisits",1,10000) : 20;
  // Go ahead and use a different default for distributed, so we don't have to wait for all users to switch to set a config line for it
  if(isDistributed)
    playSettings.flipKomiProbWhenNoCompensate = cfg.contains("flipKomiProbWhenNoCompensate") ? cfg.getDouble("flipKomiProbWhenNoCompensate",0.0,1.0) : 0.25;
  else
    playSettings.flipKomiProbWhenNoCompensate = cfg.contains("flipKomiProbWhenNoCompensate") ? cfg.getDouble("flipKomiProbWhenNoCompensate",0.0,1.0) : 0.0;
  playSettings.estimateLeadVisits = cfg.contains("estimateLeadVisits") ? cfg.getInt("estimateLeadVisits",1,10000) : 6;
  playSettings.estimateLeadProb = cfg.contains("estimateLeadProb") ? cfg.getDouble("estimateLeadProb",0.0,1.0) : 0.0;
  playSettings.fancyKomiVarying = cfg.contains("fancyKomiVarying") ? cfg.getBool("fancyKomiVarying") : false;

  playSettings.earlyForkGameProb = cfg.getDouble("earlyForkGameProb",0.0,0.5);
  playSettings.earlyForkGameExpectedMoveProp = cfg.getDouble("earlyForkGameExpectedMoveProp",0.0,1.0);
  playSettings.forkGameProb = cfg.getDouble("forkGameProb",0,0.5);
  playSettings.forkGameMinChoices = cfg.getInt("forkGameMinChoices",1,100);
  playSettings.earlyForkGameMaxChoices = cfg.getInt("earlyForkGameMaxChoices",1,100);
  playSettings.forkGameMaxChoices = cfg.getInt("forkGameMaxChoices",1,100);
  playSettings.cheapSearchProb = cfg.getDouble("cheapSearchProb",0.0,1.0);
  playSettings.cheapSearchVisits = cfg.getInt("cheapSearchVisits",1,10000000);
  playSettings.cheapSearchTargetWeight = cfg.getFloat("cheapSearchTargetWeight",0.0f,1.0f);
  playSettings.reduceVisits = cfg.getBool("reduceVisits");
  playSettings.reduceVisitsThreshold = cfg.getDouble("reduceVisitsThreshold",0.0,0.999999);
  playSettings.reduceVisitsThresholdLookback = cfg.getInt("reduceVisitsThresholdLookback",1,1000);
  playSettings.reducedVisitsMin = cfg.getInt("reducedVisitsMin",1,10000000);
  playSettings.reducedVisitsWeight = cfg.getFloat("reducedVisitsWeight",0.0f,1.0f);
  playSettings.policySurpriseDataWeight = cfg.getDouble("policySurpriseDataWeight",0.0,1.0);
  playSettings.valueSurpriseDataWeight = cfg.getDouble("valueSurpriseDataWeight",0.0,1.0);
  playSettings.useSearchValueSurprise = cfg.contains("useSearchValueSurprise") ? cfg.getBool("useSearchValueSurprise") : false;
  playSettings.scaleDataWeight = cfg.contains("scaleDataWeight") ? cfg.getDouble("scaleDataWeight",0.01,10.0) : 1.0;
  playSettings.useReanalyze = cfg.contains("useReanalyze") ? cfg.getBool("useReanalyze") : false;
  if(playSettings.useReanalyze) {
    playSettings.reanalyzeProp = cfg.getDouble("reanalyzeProp",0.0,1.0);
    playSettings.reanalyzePolicySurpriseWeight = cfg.getDouble("reanalyzePolicySurpriseWeight",0.0,100.0);
    playSettings.reanalyzeValueSurpriseWeight = cfg.getDouble("reanalyzeValueSurpriseWeight",0.0,100.0);
    playSettings.reanalyzeSurpriseExponent = cfg.getDouble("reanalyzeSurpriseExponent",0.0,10.0);
    playSettings.reanalyzeUseOutcomeTargets = cfg.getBool("reanalyzeUseOutcomeTargets");
  }
  playSettings.handicapAsymmetricPlayoutProb = cfg.getDouble("handicapAsymmetricPlayoutProb",0.0,1.0);
  playSettings.normalAsymmetricPlayoutProb = cfg.getDouble("normalAsymmetricPlayoutProb",0.0,1.0);
  playSettings.maxAsymmetricRatio = cfg.getDouble("maxAsymmetricRatio",1.0,100.0);
  playSettings.minAsymmetricCompensateKomiProb = cfg.getDouble("minAsymmetricCompensateKomiProb",0.0,1.0);
  playSettings.sekiForkHackProb = cfg.contains("sekiForkHackProb") ? cfg.getDouble("sekiForkHackProb",0.0,1.0) : 0.0;
  playSettings.forSelfPlay = true;
  playSettings.logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);

  if(playSettings.policySurpriseDataWeight + playSettings.valueSurpriseDataWeight > 1.0)
    throw StringError("policySurpriseDataWeight + valueSurpriseDataWeight > 1.0");

  //In an asymmetric game, the side without the advantage searches with as little as 2/(maxAsymmetricRatio+1) of the
  //visits it otherwise would, and self-play requires every search to have at least 5. Check the smallest searches
  //here rather than failing partway through a run. Full searches use maxVisits, which is not known here.
  if(playSettings.handicapAsymmetricPlayoutProb > 0.0 || playSettings.normalAsymmetricPlayoutProb > 0.0) {
    const double minFactor = 2.0 / (playSettings.maxAsymmetricRatio + 1.0);
    if(playSettings.cheapSearchProb > 0.0 && round(playSettings.cheapSearchVisits * minFactor) < 5)
      throw StringError("cheapSearchVisits is too small for maxAsymmetricRatio: asymmetric games could search with fewer than 5 visits");
    if(playSettings.reduceVisits && round(playSettings.reducedVisitsMin * minFactor) < 5)
      throw StringError("reducedVisitsMin is too small for maxAsymmetricRatio: asymmetric games could search with fewer than 5 visits");
  }

  return playSettings;
}
