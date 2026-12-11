import logging
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch import amp
import torch.distributed as dist
from torch.nn import functional as F
from loss.supcontrast import SupConLoss
from loss.softmax_loss import CrossEntropyLabelSmooth

def _load_hook(spec):
    """'<path to .py>:<function>' -> callable (None for ''). A relative path starts at the working folder."""
    if not spec:
        return None
    import importlib.util
    path, _, name = spec.rpartition(':')
    mod_spec = importlib.util.spec_from_file_location('eval_hook_' + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, name)


def _run_hook(fn, model, cfg, epoch, logger):
    """Call fn(model, cfg, epoch, logger) in eval mode without any change to the RNG states,
    so that a run with the hook trains bit-for-bit like a run without it. A failure is logged
    and written to <OUTPUT_DIR>/HOOK_FAILED_e<epoch>.txt. Training goes on."""
    import random, traceback
    import numpy as np
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        model.eval()
        with torch.no_grad():
            fn(model, cfg, epoch, logger)
    except Exception:
        tb = traceback.format_exc()
        logger.error('eval hook failed at epoch {}:\n{}'.format(epoch, tb))
        with open(os.path.join(cfg.OUTPUT_DIR, 'HOOK_FAILED_e{}.txt'.format(epoch)), 'w') as fh:
            fh.write(tb)
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if states[3] is not None:
            torch.cuda.set_rng_state_all(states[3])
        model.train()
        torch.cuda.empty_cache()

def do_train_stage2(cfg,
             model,
             center_criterion,
             train_loader_stage2,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_query, local_rank, start_epoch=1, id_classes=None):
    log_period = cfg.SOLVER.STAGE2.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.STAGE2.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.STAGE2.EVAL_PERIOD
    instance = cfg.DATALOADER.NUM_INSTANCE

    device = "cuda"
    epochs = cfg.SOLVER.STAGE2.MAX_EPOCHS

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)  
            num_classes = model.module.num_classes
        else:
            num_classes = model.num_classes

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    # Vessel-class losses (MODEL.CLASS_AUX): on when a class head has a weight > 0.
    aux = cfg.MODEL.CLASS_AUX
    class_aux_on = aux.MID_WEIGHT > 0 or aux.FINAL_WEIGHT > 0
    if class_aux_on:
        assert id_classes is not None, 'the class heads need MODEL.CLASS_AUX.LABELS'
        label2class = torch.tensor(id_classes, dtype=torch.long, device=device)   # train label -> class (-1 = none)
        xent_class = CrossEntropyLabelSmooth(num_classes=len(aux.NAMES))
        cls_mid_meter, cls_final_meter, cls_acc_meter = AverageMeter(), AverageMeter(), AverageMeter()

    eval_hook = _load_hook(cfg.SOLVER.STAGE2.EVAL_HOOK)

    # Clip-aware proxies (MODEL.CLIP_PROXY, F3): the memory is built from the model at the start
    # of stage 2 (also after a resume) and every REINIT_PERIOD epochs.
    proxy_w = cfg.MODEL.CLIP_PROXY.WEIGHT
    if proxy_w > 0:
        from loss.clip_proxy import ProxyMemory
        proxy_pid, proxy_clip, proxy_map, _, _, proxy_loader = train_loader_stage2.proxy_data
        proxies = ProxyMemory(cfg, proxy_pid, proxy_clip, proxy_map, device)
        # share of the samples whose clip has two or more proxies (the intra loss is 0 for the rest)
        multi_clip = torch.bincount(proxies.proxy_clip)[proxies.proxy_clip] >= 2
        intra_meter, inter_meter, active_meter = AverageMeter(), AverageMeter(), AverageMeter()

    # Counterfactual distillation (MODEL.CF_DISTILL, F2): the teacher is built once, here.
    cf_w = cfg.MODEL.CF_DISTILL.WEIGHT
    if cf_w > 0:
        from loss.cf_distill import CFDistill
        cf_distill = CFDistill(cfg)
        cf_meters = [AverageMeter() for _ in range(5)]   # mse, w*mse/task loss, valid share, context share, plate share
        cf_mse_meter, cf_ratio_meter, cf_valid_meter, cf_ctx_meter, cf_plate_meter = cf_meters

        def cf_forward(batch):
            with amp.autocast('cuda', enabled=True):
                return cf_distill.loss(model, batch)

    # Consistency loss (MODEL.BG_CONSIST): the loader gives a second view (forced swap).
    # Both views go through the model in one batch. The task losses use view 1 only.
    consist_w = cfg.MODEL.BG_CONSIST.WEIGHT
    if consist_w > 0:
        from loss.bg_consist import consistency
        consist_meter, swapped_meter = AverageMeter(), AverageMeter()

    # Swap-probability curriculum (INPUT.BG_SWAP.PROB_SCHEDULE): set in the main process
    # before the epoch's iterator forks its workers (the loader has no persistent workers).
    sched_on = bool(cfg.INPUT.BG_SWAP.PROB_SCHEDULE)
    if sched_on:
        from datasets.bg_swap import prob_for_epoch
        assert not train_loader_stage2.persistent_workers

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler('cuda')
    xent = SupConLoss(device)
    
    # train
    import time
    from datetime import timedelta
    all_start_time = time.monotonic()

    def proxy_log():   # tail of the log line: the two proxy losses (unweighted), '' when the proxies are off
        if proxy_w <= 0:
            return ''
        return ", proxy_intra: {:.3f}, proxy_inter: {:.3f}, intra_active: {:.2f}".format(
            intra_meter.avg, inter_meter.avg, active_meter.avg)

    def consist_log():   # tail of the log line: the JSD term (unweighted) and the share of swapped view 2
        if consist_w <= 0:
            return ''
        return ", consist_jsd: {:.4f}, view2_swapped: {:.2f}".format(consist_meter.avg, swapped_meter.avg)

    def cf_log():   # tail of the log line: the distillation loss (unweighted) and the batch statistics
        if cf_w <= 0:
            return ''
        return ", cf_mse: {:.4f}, cf_ratio: {:.3f}, cf_valid: {:.2f}, cf_ctx: {:.2f}, cf_plate: {:.2f}".format(
            cf_mse_meter.avg, cf_ratio_meter.avg, cf_valid_meter.avg, cf_ctx_meter.avg, cf_plate_meter.avg)

    # train
    batch = cfg.SOLVER.STAGE2.IMS_PER_BATCH
    i_ter = num_classes // batch
    left = num_classes-batch* (num_classes//batch)
    if left != 0 :
        i_ter = i_ter+1
    text_features = []
    with torch.no_grad():
        for i in range(i_ter):
            if i+1 != i_ter:
                l_list = torch.arange(i*batch, (i+1)* batch)
            else:
                l_list = torch.arange(i*batch, num_classes)
            with amp.autocast('cuda', enabled=True):
                text_feature = model(label = l_list, get_text = True)
            text_features.append(text_feature.cpu())
        text_features = torch.cat(text_features, 0).cuda()

    # Resume support: fast-forward the LR schedule so that epoch `start_epoch`
    # sees exactly the LR a fresh run would at that epoch. The loop calls
    # scheduler.step() at the top of each epoch, and get_lr() depends only on
    # last_epoch, so advancing (start_epoch - 1) steps here makes the resumed
    # schedule byte-identical to an uninterrupted run. No-op when start_epoch == 1.
    for _ in range(start_epoch - 1):
        scheduler.step()

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        if class_aux_on:
            cls_mid_meter.reset()
            cls_final_meter.reset()
            cls_acc_meter.reset()

        scheduler.step()

        if cf_w > 0:
            for m in cf_meters:
                m.reset()

        if proxy_w > 0:
            if epoch == start_epoch or (epoch - 1) % proxies.period == 0:
                proxies.init(model, proxy_loader, logger)
            intra_meter.reset()
            inter_meter.reset()
            active_meter.reset()

        if consist_w > 0:
            consist_meter.reset()
            swapped_meter.reset()
        if sched_on:
            prob = prob_for_epoch(cfg.INPUT.BG_SWAP, epoch)
            train_loader_stage2.dataset.pre_transform.prob = prob
            logger.info("Epoch[{}] background swap probability: {:.4f}".format(epoch, prob))

        model.train()
        for n_iter, data in enumerate(train_loader_stage2):
            img, vid, target_cam, target_view = data[:4]
            cf_batch = data[4] if cf_w > 0 else None   # CFCollate adds a 5th field
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            img = img.to(device)
            target = vid.to(device)
            if cfg.MODEL.SIE_CAMERA:
                target_cam = target_cam.to(device)
            else: 
                target_cam = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                proxy_clips = target_view.to(device) if proxy_w > 0 else None   # clip index, see make_dataloader
                target_view = None
            with amp.autocast('cuda', enabled=True):
                if class_aux_on:
                    score, feat, image_features, (mid_logits, final_logits) = model(
                        x = img, label = target, cam_label=target_cam, view_label=target_view)
                else:
                    if consist_w > 0:
                        n_view = img.shape[0]
                        score, feat, image_features = model(x = torch.cat([img, data[4].to(device)], 0),
                                                            label = target, cam_label=target_cam, view_label=target_view)
                        l_consist = consistency(score, n_view)   # JSD of the ID logits of view 1 and view 2
                        score = [sc[:n_view] for sc in score]
                        feat = [ft[:n_view] for ft in feat]
                        image_features = image_features[:n_view]
                    else:
                        score, feat, image_features = model(x = img, label = target, cam_label=target_cam, view_label=target_view)
                logits = image_features @ text_features.t()
                loss = loss_fn(score, feat, target, target_cam, logits)
                if class_aux_on:
                    target_class = label2class[target]
                    keep = target_class >= 0   # 'bad unit' ids have no class loss
                    n_keep = int(keep.sum())
                    if n_keep:
                        if mid_logits is not None:
                            loss_mid = xent_class(mid_logits[keep], target_class[keep])
                            loss = loss + aux.MID_WEIGHT * loss_mid
                            cls_mid_meter.update(loss_mid.item(), n_keep)
                        if final_logits is not None:
                            loss_final = xent_class(final_logits[keep], target_class[keep])
                            loss = loss + aux.FINAL_WEIGHT * loss_final
                            cls_final_meter.update(loss_final.item(), n_keep)
                            cls_acc_meter.update(
                                (final_logits[keep].argmax(1) == target_class[keep]).float().mean().item(), n_keep)

            if consist_w > 0:
                loss = loss + consist_w * l_consist
                consist_meter.update(l_consist.item(), img.shape[0])
                swapped_meter.update(data[5].float().mean().item(), img.shape[0])

            if proxy_w > 0:
                proxy_f = proxies.feature_of(feat)
                proxy_p = proxies.proxy_of(target, proxy_clips)
                l_intra, l_inter = proxies.losses(proxy_f, proxy_p, epoch)
                loss = loss + proxy_w * (l_intra + proxies.inter_weight * l_inter)

            cf_loss = None
            if cf_w > 0 and not cf_distill.two_pass:   # one graph: task loss + beta * distillation
                cf_loss, _ = cf_forward(cf_batch)
            scaler.scale(loss if cf_loss is None else loss + cf_w * cf_loss).backward()
            if cf_w > 0 and cf_distill.two_pass:   # pass 2: the task graph is freed, then beta * distillation
                cf_loss, _ = cf_forward(cf_batch)
                if cf_loss is not None:
                    scaler.scale(cf_w * cf_loss).backward()

            if proxy_w > 0:   # after the backward pass, as CAP updates in its backward
                proxies.update(proxy_f, proxy_p)
                intra_meter.update(l_intra.item(), img.shape[0])
                inter_meter.update(l_inter.item(), img.shape[0])
                active_meter.update(multi_clip[proxy_p].float().mean().item(), img.shape[0])

            scaler.step(optimizer)
            scaler.update()

            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()

            acc = (logits.max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img.shape[0])
            acc_meter.update(acc, 1)
            if cf_w > 0:
                valid = cf_batch['valid']
                n_valid = int(valid.sum())
                cf_valid_meter.update(n_valid / valid.numel(), valid.numel())
                if n_valid:
                    cf_ctx_meter.update(float(cf_batch['ctx'][valid].mean()), n_valid)
                    cf_plate_meter.update(float((cf_batch['mode'][valid] == 1).float().mean()), n_valid)
                if cf_loss is not None:
                    mse = cf_loss.item()
                    cf_mse_meter.update(mse, n_valid)
                    cf_ratio_meter.update(cf_w * mse / max(loss.item(), 1e-8), n_valid)
                    if epoch == start_epoch and n_iter == 0:
                        logger.info("cf iteration 1: mse {:.6f} (student equals teacher at the start: about 0), "
                                    "valid {}/{}, peak GPU memory {:.2f} GiB".format(
                                        mse, n_valid, valid.numel(), torch.cuda.max_memory_allocated() / 2 ** 30))

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                if class_aux_on:
                    logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, cls_mid: {:.3f}, "
                                "cls_final: {:.3f}, cls_acc: {:.3f}, Base Lr: {:.2e}"
                                .format(epoch, (n_iter + 1), len(train_loader_stage2),
                                        loss_meter.avg, acc_meter.avg, cls_mid_meter.avg, cls_final_meter.avg,
                                        cls_acc_meter.avg, scheduler.get_lr()[0]) + proxy_log() + cf_log())
                else:
                    logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                                .format(epoch, (n_iter + 1), len(train_loader_stage2),
                                        loss_meter.avg, acc_meter.avg, scheduler.get_lr()[0]) + proxy_log() + consist_log() + cf_log())

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader_stage2.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            if eval_hook is not None:
                _run_hook(eval_hook, model, cfg, epoch, logger)

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                        with torch.no_grad():
                            img = img.to(device)
                            if cfg.MODEL.SIE_CAMERA:
                                camids = camids.to(device)
                            else: 
                                camids = None
                            if cfg.MODEL.SIE_VIEW:
                                target_view = target_view.to(device)
                            else: 
                                target_view = None
                            feat = model(img, cam_label=camids, view_label=target_view)
                            evaluator.update((feat, vid, camid))
                    cmc, mAP, _, _, _, _, _ = evaluator.compute()
                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    torch.cuda.empty_cache()
            else:
                model.eval()
                for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                    with torch.no_grad():
                        img = img.to(device)
                        if cfg.MODEL.SIE_CAMERA:
                            camids = camids.to(device)
                        else: 
                            camids = None
                        if cfg.MODEL.SIE_VIEW:
                            target_view = target_view.to(device)
                        else: 
                            target_view = None
                        feat = model(img, cam_label=camids, view_label=target_view)
                        evaluator.update((feat, vid, camid))
                cmc, mAP, _, _, _, _, _ = evaluator.compute()
                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("mAP: {:.1%}".format(mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                torch.cuda.empty_cache()

    all_end_time = time.monotonic()
    total_time = timedelta(seconds=all_end_time - all_start_time)
    logger.info("Total running time: {}".format(total_time))
    print(cfg.OUTPUT_DIR)

def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)

    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []

    for n_iter, (img, pid, camid, camids, target_view, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            img = img.to(device)
            if cfg.MODEL.SIE_CAMERA:
                camids = camids.to(device)
            else: 
                camids = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            feat = model(img, cam_label=camids, view_label=target_view)
            evaluator.update((feat, pid, camid))
            img_path_list.extend(imgpath)


    cmc, mAP, _, _, _, _, _ = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    return cmc[0], cmc[4]